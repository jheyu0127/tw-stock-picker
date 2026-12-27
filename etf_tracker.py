"""自選台股 ETF 追蹤雷達（etf_tracker.py）。

專注追蹤：00406A、00919、0050
功能：
  - 自動讀取 long_term_holdings.csv 持股股數與買進均價，計算含 ETF 稅費（0.1% 證交稅）淨損益
  - 抓取最新還原日 K（Yahoo v8 優先 ＋ FinMind TaiwanStockPrice 補齊尾端）
  - 計算 MA20 / MA60 / MA120 均線位階、季線乖離率、20/60/120 日報酬、ATR14、建議分批買進區間
  - 串接官方未來 30 天除權息預告
  - 匯出 etf_tracker_summary.json 與 etf_tracker_report.html

使用方式：
  .\.venv\Scripts\python.exe etf_tracker.py
"""

import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

import free_tw_all_picker as picker

BASE_DIR = Path(__file__).resolve().parent
TARGET_ETFS = [
    ("00406A", "主動中信台灣收益"),
    ("00919", "群益台灣精選高息"),
    ("0050", "元大台灣50"),
]

BUY_FEE = 0.001425
SELL_FEE = 0.001425
ETF_TAX = 0.001


def fetch_etf_history(code: str, period: str = "1y") -> tuple[pd.DataFrame, str]:
    """抓取 ETF 歷史還原日 K，並以 FinMind TaiwanStockPrice 補齊尾端最新交易日"""
    df = picker.fetch_ohlcv_retry(f"{code}.TW", period=period)
    source = "Yahoo"
    if df is None or df.empty:
        # 備援：直接用 FinMind 抓取近一年日線
        start_s = (datetime.date.today() - datetime.timedelta(days=400)).strftime("%Y-%m-%d")
        rows = picker.fetch_finmind_dataset("TaiwanStockPrice", code, start_s)
        if rows:
            recs = []
            for r in rows:
                c = pd.to_numeric(r.get("close"), errors="coerce")
                if pd.notna(c) and c > 0:
                    recs.append({
                        "Date": pd.to_datetime(r.get("date")),
                        "Open": float(pd.to_numeric(r.get("open"), errors="coerce") or c),
                        "High": float(pd.to_numeric(r.get("max"), errors="coerce") or c),
                        "Low": float(pd.to_numeric(r.get("min"), errors="coerce") or c),
                        "Close": float(c),
                        "Volume": float(pd.to_numeric(r.get("Trading_Volume"), errors="coerce") or 0.0),
                    })
            if recs:
                df = pd.DataFrame(recs).set_index("Date").sort_index()
                source = "FinMind"
        return df if df is not None else pd.DataFrame(), source

    # 以 FinMind 補齊最新交易日
    last_dt = pd.to_datetime(df.index.max())
    start_s = (last_dt - datetime.timedelta(days=5)).strftime("%Y-%m-%d")
    rows = picker.fetch_finmind_dataset("TaiwanStockPrice", code, start_s)
    if rows:
        new_rows = []
        for r in rows:
            dt = pd.to_datetime(r.get("date"))
            c = pd.to_numeric(r.get("close"), errors="coerce")
            if dt > last_dt and pd.notna(c) and c > 0:
                new_rows.append({
                    "Date": dt,
                    "Open": float(pd.to_numeric(r.get("open"), errors="coerce") or c),
                    "High": float(pd.to_numeric(r.get("max"), errors="coerce") or c),
                    "Low": float(pd.to_numeric(r.get("min"), errors="coerce") or c),
                    "Close": float(c),
                    "Volume": float(pd.to_numeric(r.get("Trading_Volume"), errors="coerce") or 0.0),
                })
        if new_rows:
            add_df = pd.DataFrame(new_rows).set_index("Date")
            df = pd.concat([df, add_df]).sort_index()
            df = df[~df.index.duplicated(keep="last")]
            source = "Yahoo+FinMind"
    return df, source


def run_etf_tracker() -> dict:
    picker.load_dotenv_file()
    holdings = picker.load_long_term_holdings()
    hold_map = {}
    if not holdings.empty:
        for _, r in holdings.iterrows():
            hold_map[str(r["代號"]).strip().upper()] = {
                "shares": int(round(float(r["股數"]))),
                "cost_px": float(r["買進均價"]),
                "entry_date": str(r.get("進場日", "")),
            }

    exdiv_map = picker.fetch_upcoming_exdiv_30d(days_ahead=30)
    results = []

    for code, default_name in TARGET_ETFS:
        df, src = fetch_etf_history(code, period="1y")
        if df.empty:
            results.append({"代號": code, "名稱": default_name, "狀態": "無法取得報價"})
            continue

        c = df["Close"]
        px = float(c.iloc[-1])
        latest_dt = df.index[-1].strftime("%Y-%m-%d")
        ma5 = float(c.tail(5).mean()) if len(c) >= 5 else px
        ma10 = float(c.tail(10).mean()) if len(c) >= 10 else px
        ma20 = float(c.tail(20).mean()) if len(c) >= 20 else np.nan
        ma60 = float(c.tail(60).mean()) if len(c) >= 60 else np.nan
        ma120 = float(c.tail(120).mean()) if len(c) >= 120 else np.nan
        atr14 = picker.compute_atr14(df)

        bias60 = (px / ma60 - 1.0) * 100.0 if np.isfinite(ma60) and ma60 > 0 else np.nan
        ret20 = (px / float(c.iloc[-21]) - 1.0) * 100.0 if len(c) >= 21 else np.nan
        ret60 = (px / float(c.iloc[-61]) - 1.0) * 100.0 if len(c) >= 61 else np.nan
        ret120 = (px / float(c.iloc[-121]) - 1.0) * 100.0 if len(c) >= 121 else np.nan

        bz = picker.calc_suggested_buy_zone(
            px, ma5, ma10,
            ma20 if np.isfinite(ma20) else px,
            ma60 if np.isfinite(ma60) else px,
            atr14,
            is_etf=True,
        )

        # 趨勢位階判讀
        if np.isfinite(ma60) and px >= ma60:
            trend = "🟢 多頭（站上季線）"
        elif (np.isfinite(ma120) and px >= ma120) or (np.isfinite(ma20) and px >= ma20):
            trend = "🟡 震盪警戒（守月線或半年線）"
        elif np.isfinite(ma20) and px < ma20:
            trend = "🔴 弱勢空頭（跌破均線）"
        else:
            trend = "⚪ 歷史天數不足"

        h = hold_map.get(code.upper())
        if h and h["shares"] > 0 and h["cost_px"] > 0:
            shares = h["shares"]
            cost_px = h["cost_px"]
            cost_amt = shares * cost_px * (1.0 + BUY_FEE)
            net_val = shares * px * (1.0 - SELL_FEE - ETF_TAX)
            pnl = int(round(net_val - cost_amt))
            ret_pct = round((net_val / cost_amt - 1.0) * 100.0, 2)
        else:
            shares, cost_px, pnl, ret_pct = 0, None, None, None

        results.append({
            "代號": code,
            "名稱": default_name,
            "報價日": latest_dt,
            "來源": src,
            "最新收盤": round(px, 2),
            "MA20": round(ma20, 2) if np.isfinite(ma20) else "—",
            "MA60": round(ma60, 2) if np.isfinite(ma60) else "—",
            "MA120": round(ma120, 2) if np.isfinite(ma120) else "—",
            "季線乖離(%)": round(bias60, 2) if np.isfinite(bias60) else "—",
            "20日(%)": round(ret20, 2) if np.isfinite(ret20) else "—",
            "60日(%)": round(ret60, 2) if np.isfinite(ret60) else "—",
            "120日(%)": round(ret120, 2) if np.isfinite(ret120) else "—",
            "建議買進區間": bz.get("zone_str", "—"),
            "趨勢狀態": trend,
            "持有股數": shares,
            "買進均價": cost_px if cost_px is not None else "—",
            "含稅費淨損益": pnl if pnl is not None else "—",
            "報酬率(%)": ret_pct if ret_pct is not None else "—",
            "30日除息預告": exdiv_map.get(code, "無"),
        })

    df_out = pd.DataFrame(results)
    print("\n=== 自選 ETF 追蹤雷達（00406A / 00919 / 0050）===")
    print(df_out[["代號", "名稱", "最新收盤", "MA20", "MA60", "季線乖離(%)", "20日(%)", "60日(%)", "趨勢狀態", "持有股數", "含稅費淨損益", "報酬率(%)", "30日除息預告"]].to_string(index=False))

    payload = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "etfs": results,
    }
    (BASE_DIR / "etf_tracker_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 產出精簡 HTML 報告
    rows_html = ""
    for r in results:
        pnl_v = r.get("含稅費淨損益")
        ret_v = r.get("報酬率(%)")
        if isinstance(pnl_v, (int, float)) and isinstance(ret_v, (int, float)):
            c_col = "#dc2626" if pnl_v > 0 else ("#16a34a" if pnl_v < 0 else "#475569")
            pnl_html = f"<span style='color:{c_col};font-weight:700;'>{pnl_v:+,} 元 ({ret_v:+.2f}%)</span>"
        else:
            pnl_html = "—"
        rows_html += f"""
        <tr style="border-bottom:1px solid #e2e8f0;">
          <td style="padding:10px 8px;font-weight:700;">{r['代號']}<br><span style="font-size:11px;color:#64748b;font-weight:400;">{r['名稱']}</span></td>
          <td style="padding:10px 8px;text-align:right;font-weight:700;">{r.get('最新收盤', '—')}</td>
          <td style="padding:10px 8px;text-align:right;">{r.get('MA20', '—')} / {r.get('MA60', '—')} / {r.get('MA120', '—')}</td>
          <td style="padding:10px 8px;text-align:right;">{r.get('季線乖離(%)', '—')}%</td>
          <td style="padding:10px 8px;text-align:right;">{r.get('20日(%)', '—')}% / {r.get('60日(%)', '—')}%</td>
          <td style="padding:10px 8px;text-align:center;">{r.get('建議買進區間', '—')}</td>
          <td style="padding:10px 8px;text-align:center;font-weight:600;">{r.get('趨勢狀態', '—')}</td>
          <td style="padding:10px 8px;text-align:right;">{r.get('持有股數', 0):,} 股<br><span style="font-size:11px;color:#64748b;">均價 {r.get('買進均價', '—')}</span></td>
          <td style="padding:10px 8px;text-align:right;">{pnl_html}</td>
          <td style="padding:10px 8px;text-align:center;">{r.get('30日除息預告', '無')}</td>
        </tr>"""

    html = f"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="UTF-8"><title>自選 ETF 追蹤雷達</title></head>
<body style="font-family:'Microsoft JhengHei',sans-serif;background:#f1f5f9;padding:24px;color:#0f172a;">
<div style="max-width:1060px;margin:0 auto;background:#fff;border-radius:10px;border:1px solid #cbd5e1;overflow:hidden;">
  <div style="background:#0f172a;color:#fff;padding:18px 24px;">
    <h2 style="margin:0;font-size:19px;">📊 自選台股 ETF 追蹤雷達（00406A / 00919 / 0050）</h2>
    <div style="font-size:12px;color:#cbd5e1;margin-top:4px;">更新時間：{payload['generated_at']} ｜ 證交稅率已套用 ETF 專屬 0.1%</div>
  </div>
  <div style="padding:18px 24px;overflow-x:auto;">
    <table style="width:100%;border-collapse:collapse;font-size:13px;min-width:900px;">
      <thead><tr style="background:#e2e8f0;color:#1e293b;">
        <th style="padding:8px;text-align:left;">代號／名稱</th>
        <th style="padding:8px;text-align:right;">最新收盤</th>
        <th style="padding:8px;text-align:right;">MA20 / MA60 / MA120</th>
        <th style="padding:8px;text-align:right;">季線乖離</th>
        <th style="padding:8px;text-align:right;">20日 / 60日</th>
        <th style="padding:8px;text-align:center;">建議買進區間</th>
        <th style="padding:8px;text-align:center;">趨勢狀態</th>
        <th style="padding:8px;text-align:right;">持有股數</th>
        <th style="padding:8px;text-align:right;">含稅費淨損益</th>
        <th style="padding:8px;text-align:center;">30日除息預告</th>
      </tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>
</div></body></html>"""
    (BASE_DIR / "etf_tracker_report.html").write_text(html, encoding="utf-8")
    print("\n已匯出：etf_tracker_summary.json、etf_tracker_report.html")
    return payload


if __name__ == "__main__":
    run_etf_tracker()
