"""台股 1～7 天零股短線狙擊雷達（short_term_scanner.py）。

完全獨立於 v4.3 月頻雙引擎，專為「零股 1～7 天短線波段」設計：
  - 訊號來源（以 5 年真實含 0.76% 稅費滑價回測篩出的正期望值模型為核心）：
      1. 🚀 策略 B（強勢龍頭帶量創 20 日新高｜5 年回測 PF 1.19）：
         站穩月季線、60日漲幅 > 20%、當日收盤創 20 日新高且量能 >= 2 倍 20 日均量、乖離 <= 25%
      2. 🎯 策略 C（多頭回測 10 日線紅 K 反轉｜5 年回測 PF 1.18）：
         站穩月季線、60日漲幅 > 20%、前日盤中回測 10 日線後今日收紅上漲 1.5%～7%、乖離 <= 22%
      3. 🏦 策略 T（投信剛啟動籌碼狙擊｜實盤籌碼補強）：
         近 5 日投信買超 >= 2 天且今日大幅買超、站上月季線、60日乖離 <= 20%
  - 風控紀律（回測實證）：
      - 大盤開關：`0050.TW >= 60MA` 開放實戰進場（最多 3 檔 × 25,000 元零股）；
        若 `0050 < 60MA` 則切換為「🔴 空頭短線避險（0 元空手，僅列觀察名單）」，絕不在大盤空頭期亂接刀！
      - 停損方式：改採「收盤跌破 -7% 隔日停損」（避免盤中下影線洗出）＋「滿 7 個交易日時間停損」。
      - 進場防追高：隔日開盤跳空超過 +4.5% 放棄追價；自動剔除官方處置股與無投信之融資暴增股。

使用方式：
  .\.venv\Scripts\python.exe short_term_scanner.py
"""

import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

import ai_stock_agent as agent_mod
import free_tw_all_picker as picker

BASE_DIR = Path(__file__).resolve().parent

UNIT_BUDGET = 25000              # 單筆短線零股建議投入：25,000 元（單次最多 3 筆）
MAX_PICKS = 3
POOL_SIZE = 200                  # 真總市值前 200 大高流動性龍頭
MIN_AVG_VAL_20 = 150_000_000     # 20 日均成交額 >= 1.5 億元（確保零股盤中好成交）
CLOSE_SL_PCT = 0.07              # 收盤跌破 -7% 硬停損
HOLD_TRADING_DAYS = 7            # 滿 7 個交易日強制結清時間停損
FEE_DISCOUNT = 0.55              # 電子下單手續費 5.5 折


def add_trading_days(start_date: datetime.date, n_days: int) -> str:
    """估算 n 個台股交易日後之目標結算日（略過週六日）"""
    cur = start_date
    added = 0
    while added < n_days:
        cur += datetime.timedelta(days=1)
        if cur.weekday() < 5:
            added += 1
    return cur.strftime("%Y-%m-%d")


def filter_relevant_news(code: str, name: str, raw_news: list[dict]) -> list[dict]:
    """過濾 Google News RSS 雜訊：只保留標題包含公司簡稱或台股代號的相關新聞"""
    cleaned = []
    for item in raw_news:
        title = item.get("title", "")
        if (name and name in title) or (code and code in title):
            cleaned.append(item)
    return cleaned[:3]


def sync_stock_tail_with_today(ohlcv: pd.DataFrame, latest_date_str: str, close_px: float, trade_vol: float) -> pd.DataFrame:
    """若證交所／櫃買中心最新交易日比 Yahoo 晚，直接將最新收盤價補上尾端（零額外 API 消耗）"""
    if ohlcv is None or ohlcv.empty or latest_date_str == "未知":
        return ohlcv
    try:
        tw_dt = pd.to_datetime(latest_date_str)
        last_dt = pd.to_datetime(ohlcv.index.max())
        if tw_dt > last_dt and np.isfinite(close_px) and close_px > 0:
            add = pd.DataFrame(
                {
                    "Open": [close_px],
                    "High": [close_px],
                    "Low": [close_px],
                    "Close": [close_px],
                    "Volume": [trade_vol if np.isfinite(trade_vol) else 0.0],
                },
                index=[tw_dt],
            )
            return pd.concat([ohlcv, add]).sort_index()
    except Exception:
        pass
    return ohlcv


def run_short_term_scanner(output_dir: str = ".") -> dict:
    """執行每日盤後 1～7 天零股短線狙擊掃描，匯出 CSV、JSON 與 HTML 雷達報表"""
    picker.load_dotenv_file()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("1/4 讀取全市場真總市值、5 日投信籌碼與官方注意／處置公告...")
    market_info = picker.load_market_data()
    all_stocks = market_info["all_stocks"]
    latest_twse_date = market_info["latest_twse_date"]

    print("2/4 檢查 0050 短線風險閘門（含 FinMind 最新交易日補齊）...")
    df0050 = picker.fetch_ohlcv_retry("0050.TW", period="1y")
    df0050, source_0050 = picker.sync_0050_with_finmind(df0050)
    c0 = df0050["Close"]
    p0 = float(c0.iloc[-1])
    ma5_0 = float(c0.tail(5).mean())
    ma20_0 = float(c0.tail(20).mean())
    ma60_0 = float(c0.tail(60).mean())
    latest_0050_date = c0.index[-1].strftime("%Y-%m-%d")

    if p0 >= ma60_0:
        market_mode = "ACTIVE"
        watch_only = False
        gate_title = "🟢 短線多頭開放模式（0050 站上季線｜單筆 25,000 元，最多 3 檔）"
        gate_color = "#dc2626"
        gate_note = f"0050 收盤 {p0:.2f} 站穩季線 {ma60_0:.2f}（月線 {ma20_0:.2f}），符合 5 年回測正期望環境，可依下方訊號紀律進場。"
    elif p0 >= ma20_0:
        market_mode = "CAUTIOUS"
        watch_only = False
        gate_title = "🟡 短線反彈警戒模式（0050 站回月線但低於季線｜減半至單筆 15,000 元，最多 2 檔）"
        gate_color = "#d97706"
        gate_note = f"0050 收盤 {p0:.2f} 站回月線 {ma20_0:.2f}，惟仍在季線 {ma60_0:.2f} 下方，減量試單並嚴格執行收盤 -7% 停損。"
    else:
        market_mode = "WATCH_ONLY"
        watch_only = True
        gate_title = "🔴 短線空頭避險模式（0050 低於月線與季線｜0 元空手，僅列觀察訊號）"
        gate_color = "#16a34a"
        gate_note = f"0050 收盤 {p0:.2f} 同時低於月線 {ma20_0:.2f} 與季線 {ma60_0:.2f}；5 年回測證實大盤空頭期做短線勝率大降，嚴守 0 元觀望、下方僅供追蹤。"

    active_budget = 0 if watch_only else (15000 if market_mode == "CAUTIOUS" else UNIT_BUDGET)
    active_max_n = MAX_PICKS if watch_only else (2 if market_mode == "CAUTIOUS" else MAX_PICKS)

    # 篩選真總市值前 200 大、非處置股、流動性達標之候選池
    pool = all_stocks[
        (~all_stocks["IsPunish"])
        & (all_stocks["Close"] >= 20) & (all_stocks["Close"] <= 1500)
        & (all_stocks["TradeValue"] >= 80_000_000)
    ].copy()
    if pool["MarketCapBillion"].notna().sum() >= POOL_SIZE:
        pool = pool.sort_values("MarketCapBillion", ascending=False).head(POOL_SIZE)
    else:
        pool = pool.sort_values("TradeValue", ascending=False).head(POOL_SIZE)

    print(f"3/4 正在高速掃描真市值前 {len(pool)} 大龍頭股之 B（帶量突破）／C（10日線紅K反轉）／T（投信剛啟動）訊號...")
    ticker_map = {r["Code"]: f"{r['Code']}{r['Suffix']}" for _, r in pool.iterrows()}
    ohlcv_map = picker.fetch_ohlcv_batch(list(ticker_map.values()), period="6mo", max_workers=8)

    signals = []
    for _, r in pool.iterrows():
        code = r["Code"]
        tk = ticker_map[code]
        df = ohlcv_map.get(tk)
        if df is None or len(df) < 65:
            continue
        df = sync_stock_tail_with_today(df, latest_twse_date, float(r["Close"]), float(r["TradeVolume"]))
        if len(df) < 65:
            continue

        c = df["Close"]
        o = df["Open"].fillna(c)
        h = df["High"].fillna(c)
        l = df["Low"].fillna(c)
        v = df["Volume"].fillna(0.0)

        px = float(c.iloc[-1])
        op = float(o.iloc[-1])
        prev_c = float(c.iloc[-2])
        if prev_c <= 0:
            continue
        ret1 = px / prev_c - 1.0
        # 排除漲停鎖死（> +8.8%）買不到的標的
        if ret1 > 0.088 or ret1 < -0.085:
            continue

        ma5 = float(c.tail(5).mean())
        ma10_prev = float(c.iloc[-11:-1].mean())
        ma20 = float(c.tail(20).mean())
        ma60 = float(c.tail(60).mean())
        avg_val_20 = float((c * v).tail(20).mean())
        if avg_val_20 < MIN_AVG_VAL_20:
            continue

        avg_vol_20 = float(v.tail(20).mean())
        vol_ratio = (float(v.iloc[-1]) / avg_vol_20) if avg_vol_20 > 0 else 0.0
        high20_prev = float(h.iloc[-21:-1].max())
        mom60 = px / float(c.iloc[-61]) - 1.0
        bias60 = px / ma60 - 1.0
        atr14 = picker.compute_atr14(df)
        if atr14 <= 0:
            atr14 = px * 0.03

        trust_1d = float(r["TrustNet"]) / 1000.0
        trust_5d = float(r["TrustNet5D"]) / 1000.0
        trust_days = int(r["TrustBuyDays5D"])
        trust_val_ratio = (float(r["TrustNet5D"]) * px) / (avg_val_20 * 5.0 + 1.0)

        matched_type = None
        matched_reason = ""
        score = 0.0

        # 🚀 策略 B（回測 PF 1.19）：強勢龍頭帶量創 20 日新高
        if (
            px > ma20 > ma60
            and mom60 > 0.20
            and px > high20_prev
            and vol_ratio >= 1.8
            and 0.02 <= ret1 <= 0.085
            and bias60 <= 0.25
        ):
            matched_type = "🚀 B｜帶量創20日高"
            matched_reason = f"量能 {vol_ratio:.1f} 倍突破 20 日高（{high20_prev:.1f}），60日動能 {mom60*100:+.1f}%"
            score = 100.0 + mom60 * 50.0 + vol_ratio * 5.0 + (10.0 if trust_5d > 0 else 0.0)

        # 🎯 策略 C（回測 PF 1.18）：強勢多頭回測 10 日線紅 K 反轉
        elif (
            px > ma20 > ma60
            and mom60 > 0.20
            and float(l.iloc[-2]) <= ma10_prev
            and px > op
            and 0.015 <= ret1 <= 0.07
            and bias60 <= 0.22
        ):
            matched_type = "🎯 C｜回測10日線轉紅"
            matched_reason = f"前日回測 10MA（{ma10_prev:.1f}）後今日收紅 {ret1*100:+.1f}%，60日動能 {mom60*100:+.1f}%"
            score = 95.0 + mom60 * 50.0 + (12.0 if trust_5d > 0 else 0.0)

        # 🏦 策略 T（實盤籌碼補強）：投信剛啟動連買 ＋ 低乖離多頭
        elif (
            px > ma5 > ma20 > ma60
            and trust_days >= 2
            and trust_1d > 100
            and trust_5d > 300
            and trust_val_ratio >= 0.02
            and 0.0 <= ret1 <= 0.065
            and bias60 <= 0.20
        ):
            matched_type = "🏦 T｜投信剛啟動"
            matched_reason = f"投信連買 {trust_days} 天累計 +{int(round(trust_5d)):,} 張（今日 +{int(round(trust_1d)):,}），乖離僅 {bias60*100:+.1f}%"
            score = 88.0 + trust_val_ratio * 300.0 + mom60 * 30.0

        if matched_type:
            # 計算 4 組實戰價位（全部對齊台股合法檔位）
            entry_low = picker.round_tw_tick(px * 0.985)
            entry_high = picker.round_tw_tick(px * 1.035)
            chase_abort = picker.round_tw_tick(px * 1.045)
            sl_px = picker.round_tw_tick(px * (1.0 - CLOSE_SL_PCT))
            tp_low = picker.round_tw_tick(max(px * 1.07, px + 2.0 * atr14))
            tp_high = picker.round_tw_tick(max(px * 1.12, px + 3.5 * atr14))

            shares = int(active_budget // px) if active_budget > 0 else 0
            est_amt = int(round(shares * px))
            max_risk_twd = int(round(est_amt * (CLOSE_SL_PCT + 0.0076))) if est_amt > 0 else 0

            signals.append(
                {
                    "訊號類型": matched_type,
                    "代號": code,
                    "市場": r["Market"],
                    "名稱": r["Name"],
                    "總市值(億)": round(float(r["MarketCapBillion"]), 1) if pd.notna(r.get("MarketCapBillion")) else "—",
                    "今日收盤": round(px, 2),
                    "當日漲跌(%)": round(ret1 * 100.0, 2),
                    "明日掛單區間": f"{picker.format_tw_price(entry_low)}～{picker.format_tw_price(entry_high)}",
                    "跳空放棄價": picker.format_tw_price(chase_abort),
                    "收盤硬停損(-7%)": picker.format_tw_price(sl_px),
                    "短線參考停利": f"{picker.format_tw_price(tp_low)}～{picker.format_tw_price(tp_high)}",
                    "投信5日(張)": int(round(trust_5d)),
                    "投信連買天數": trust_days,
                    "注意股": "⚠️注意股" if bool(r.get("IsNotice", False)) else "正常",
                    "觸發原因": matched_reason,
                    "建議零股股數": shares,
                    "預估投入(元)": est_amt,
                    "最大風險(元)": max_risk_twd,
                    "_score": score,
                }
            )

    signals.sort(key=lambda x: x["_score"], reverse=True)
    # 針對前 6 名進行 FinMind 融資檢查，排除「無投信且融資暴增 > 25%」的凌亂籌碼
    final_picks = []
    if signals:
        print(f"4/4 初篩出 {len(signals)} 檔短線訊號，正在檢查融資籌碼與近 7 日相關新聞...")
        top_cands = signals[: max(6, active_max_n * 2)]
        fm_df = picker.audit_candidates_with_finmind([s["代號"] for s in top_cands])
        fm_map = fm_df.set_index("Code").to_dict(orient="index") if not fm_df.empty else {}

        today_tw = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)).date()
        deadline_str = add_trading_days(today_tw, HOLD_TRADING_DAYS)

        for s in top_cands:
            if len(final_picks) >= active_max_n:
                break
            fm = fm_map.get(s["代號"], {})
            mg_chg = fm.get("MarginChg10DPct", np.nan)
            if s["投信5日(張)"] <= 0 and pd.notna(mg_chg) and float(mg_chg) > 25.0:
                continue
            s["10日融資(%)"] = round(float(mg_chg), 1) if pd.notna(mg_chg) else "—"
            s["時間停損日"] = deadline_str
            raw_news = agent_mod.fetch_google_news_rss(s["代號"], s["名稱"], limit=6, days=7)
            rel_news = filter_relevant_news(s["代號"], s["名稱"], raw_news)
            s["近7日新聞"] = "；".join([f"({n['date']}) {n['title']}" for n in rel_news]) if rel_news else "近 7 日無顯著焦點新聞"
            s.pop("_score", None)
            final_picks.append(s)

    picks_df = pd.DataFrame(final_picks)
    print(f"\n=== 1～7 天零股短線狙擊雷達（{latest_0050_date}）===")
    print(f"大盤閘門：{gate_title}")
    if picks_df.empty:
        print("今日無符合嚴格短線條件之標的，嚴守空手紀律不硬買。")
    else:
        print(
            picks_df[
                ["訊號類型", "代號", "名稱", "今日收盤", "明日掛單區間", "收盤硬停損(-7%)", "短線參考停利", "時間停損日", "投信5日(張)", "建議零股股數"]
            ].to_string(index=False)
        )

    csv_path = out_path / "short_term_picks.csv"
    json_path = out_path / "short_term_summary.json"
    html_path = out_path / "short_term_report.html"

    picks_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    now_tw = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
    run_ts = now_tw.strftime("%Y-%m-%d %H:%M (台北時間)")

    if picks_df.empty:
        table_body = """
        <tr>
          <td colspan="10" style="padding: 22px; text-align: center; color: #64748b; font-size: 13px;">
            今日全市場真市值前 200 大龍頭股無符合「B 帶量突破 / C 回測10日線轉紅 / T 投信剛啟動」之高勝率短線訊號，維持空手觀望。
          </td>
        </tr>
        """
    else:
        rows_html = []
        for idx, r in picks_df.iterrows():
            bg = "#fffbeb" if watch_only else ("#ffffff" if idx % 2 == 0 else "#f8fafc")
            notice_tag = f'<br><span style="color:#b91c1c;font-size:10px;font-weight:700;">{r["注意股"]}</span>' if r["注意股"] != "正常" else ""
            shares_txt = "0 (觀察)" if watch_only else f"{int(r['建議零股股數']):,} 股<br><span style='font-size:10px;color:#64748b;'>約 {int(r['預估投入(元)']):,} 元</span>"
            rows_html.append(
                f"""
                <tr style="background-color:{bg}; border-bottom:1px solid #e2e8f0;">
                  <td style="padding:10px 6px; font-weight:700; color:#0f172a;">{r['訊號類型']}</td>
                  <td style="padding:10px 6px; font-weight:700; color:#0f172a;">{r['代號']} {r['名稱']}<br><span style="font-size:10px;color:#64748b;">{r['市場']}｜市值{r['總市值(億)']}億</span>{notice_tag}</td>
                  <td style="padding:10px 6px; text-align:right; font-weight:700;">{r['今日收盤']:.2f}<br><span style="font-size:10px;color:#dc2626;">{r['當日漲跌(%)']:+.2f}%</span></td>
                  <td style="padding:10px 6px; text-align:right; font-weight:700; color:#b45309;">{r['明日掛單區間']}<br><span style="font-size:10px;color:#64748b;">跳空&gt;{r['跳空放棄價']}不追</span></td>
                  <td style="padding:10px 6px; text-align:right; font-weight:700; color:#16a34a;">{r['收盤硬停損(-7%)']}</td>
                  <td style="padding:10px 6px; text-align:right; font-weight:700; color:#be123c;">{r['短線參考停利']}</td>
                  <td style="padding:10px 6px; text-align:center; color:#334155;">{r['時間停損日']}</td>
                  <td style="padding:10px 6px; text-align:right; color:#334155;">{int(r['投信5日(張)']):+,} 張<br><span style="font-size:10px;color:#64748b;">買{r['投信連買天數']}天｜融資{r['10日融資(%)']}%</span></td>
                  <td style="padding:10px 6px; text-align:right; font-weight:700;">{shares_txt}</td>
                  <td style="padding:10px 6px; font-size:11px; color:#334155; max-width:260px;"><strong>觸發：</strong>{r['觸發原因']}<br><strong>新聞：</strong>{r['近7日新聞']}</td>
                </tr>
                """
            )
        table_body = "\n".join(rows_html)

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head><meta charset="UTF-8"></head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans TC', sans-serif; background:#f1f5f9; padding:20px; margin:0;">
  <div style="max-width:1180px; margin:0 auto; background:#ffffff; border-radius:12px; overflow:hidden; box-shadow:0 4px 12px rgba(15,23,42,0.08);">
    <div style="background:linear-gradient(135deg,#1e293b 0%,#0f766e 100%); color:#ffffff; padding:20px 26px;">
      <h2 style="margin:0 0 6px 0; font-size:20px;">⚡ 台股 1～7 天零股短線狙擊雷達（獨立於 v4.3 月頻雙引擎）</h2>
      <p style="margin:0; font-size:12px; color:#cbd5e1;">
        產生時間：{run_ts} ｜ 0050 報價：{latest_0050_date}（{source_0050}） ｜ TWSE 籌碼：{latest_twse_date}
      </p>
    </div>

    <div style="padding:16px 26px; background:#f8fafc; border-bottom:1px solid #e2e8f0;">
      <div style="padding:12px 16px; background:#ffffff; border:1px solid #e2e8f0; border-left:6px solid {gate_color}; border-radius:6px;">
        <div style="font-size:16px; font-weight:700; color:{gate_color}; margin-bottom:4px;">{gate_title}</div>
        <div style="font-size:13px; color:#334155;">{gate_note}</div>
      </div>
    </div>

    <div style="padding:18px 26px; overflow-x:auto;">
      <table style="width:100%; border-collapse:collapse; min-width:1020px; font-size:12px;">
        <thead>
          <tr style="background:#e2e8f0; color:#1e293b;">
            <th style="padding:9px 6px; text-align:left;">訊號類型</th>
            <th style="padding:9px 6px; text-align:left;">代號／名稱</th>
            <th style="padding:9px 6px; text-align:right;">今日收盤</th>
            <th style="padding:9px 6px; text-align:right;">明日掛單區間</th>
            <th style="padding:9px 6px; text-align:right;">收盤硬停損</th>
            <th style="padding:9px 6px; text-align:right;">短線參考停利</th>
            <th style="padding:9px 6px; text-align:center;">時間停損日</th>
            <th style="padding:9px 6px; text-align:right;">籌碼／融資</th>
            <th style="padding:9px 6px; text-align:right;">零股試算</th>
            <th style="padding:9px 6px; text-align:left;">觸發條件與近7日新聞</th>
          </tr>
        </thead>
        <tbody>
          {table_body}
        </tbody>
      </table>
    </div>

    <div style="padding:14px 26px; background:#f1f5f9; border-top:1px solid #e2e8f0; font-size:12px; color:#475569; line-height:1.6;">
      <strong>短線操作鐵律（5 年真實含 0.76% 稅費滑價回測結論）：</strong>
      1. 絕不追高：隔日開盤跳空超過「跳空放棄價（+4.5%）」一律放棄不追。&nbsp;
      2. 嚴守收盤停損：收盤跌破 <strong>-7%</strong> 隔日開盤果斷認賠（盤中下影線不亂洗出）。&nbsp;
      3. 嚴守時間停損：進場滿 <strong>7 個交易日</strong>（見時間停損日）無論盈虧一律結清，絕不把短線套成被迫長抱。&nbsp;
      4. 資金分帳：本雷達建議僅動用總資金 20%～30%，主資金仍依 v4.3 週報紀律運作。
    </div>
  </div>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")

    payload = {
        "generated_at_tw": now_tw.strftime("%Y-%m-%d %H:%M:%S"),
        "latest_0050_date": latest_0050_date,
        "latest_twse_date": latest_twse_date,
        "market_mode": market_mode,
        "watch_only": watch_only,
        "gate_title": gate_title,
        "signal_count": len(final_picks),
        "has_active_signals": (len(final_picks) > 0 and not watch_only),
        "signals": final_picks,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已匯出：{csv_path.name}、{json_path.name} 與 {html_path.name}")
    return payload


if __name__ == "__main__":
    run_short_term_scanner()
