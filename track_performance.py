import argparse
import glob
import json
import os
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

_YF_SESSION = requests.Session()
_YF_SESSION.headers.update(
    {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
)

# ==========================================
# 1. 對帳參數設定（對齊 v4.0 / v4.1 實戰交易規則）
# ==========================================
HISTORY_DIR = "history"          # 存放每週 CSV 的資料夾
INITIAL_CAPITAL = 100000.0       # 模擬起算本金（新台幣 10 萬元）
BUY_FEE = 0.001425               # 買進手續費 0.1425%
SELL_FEE = 0.001425              # 賣出手續費 0.1425%
STOCK_TAX = 0.003                # 個股證交稅 0.3%
ETF_TAX = 0.001                  # ETF (0050) 證交稅 0.1%
DISASTER_SL_PCT = 0.20           # 20% 極端災難底線檢查


def plot_equity_curve(curve_points: list[dict], output_path: str = "performance_chart.png") -> bool:
    """輸出策略真實淨值 vs 0050 對照折線圖（以 100,000 元為起點）"""
    cdf = pd.DataFrame(curve_points)
    if len(cdf) < 2:
        print("資料點不足（少於 2 期），略過繪製淨值折線圖。")
        return False

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    dates = cdf["Date"]
    strat = cdf["Strategy"]
    bench = cdf["Bench0050"]

    # 繪製策略淨值與 0050 買進持有基準線
    ax.plot(dates, strat, label="Dual-Engine Strategy (v4.3)", color="#1d4ed8", linewidth=2.4, marker="o", markersize=5)
    ax.plot(dates, bench, label="0050 Buy & Hold", color="#64748b", linewidth=2.0, linestyle="--", marker="s", markersize=4)

    # 超額報酬區間著色（領先填淺藍、落後填淺紅）
    ax.fill_between(dates, strat, bench, where=(strat >= bench), interpolate=True, color="#3b82f6", alpha=0.12)
    ax.fill_between(dates, strat, bench, where=(strat < bench), interpolate=True, color="#ef4444", alpha=0.10)

    # 基準線（初始本金 100,000 元）
    ax.axhline(INITIAL_CAPITAL, color="#94a3b8", linewidth=1.0, linestyle=":")

    # 標註最新一期數值
    last_d = dates.iloc[-1]
    last_s = strat.iloc[-1]
    last_b = bench.iloc[-1]
    ax.annotate(
        f"Strategy: {last_s:,.0f} ({(last_s / INITIAL_CAPITAL - 1) * 100:+.1f}%)",
        xy=(last_d, last_s),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="#1d4ed8",
    )
    ax.annotate(
        f"0050: {last_b:,.0f} ({(last_b / INITIAL_CAPITAL - 1) * 100:+.1f}%)",
        xy=(last_d, last_b),
        xytext=(8, -12),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="#475569",
    )

    # 座標軸與標題樣式（維持英文標籤以避免雲端伺服器中文字型缺字）
    ax.set_title("Real-Time Equity Curve: Dual-Engine Strategy vs 0050", fontsize=13, fontweight="bold", color="#0f172a", pad=12)
    ax.set_ylabel("Portfolio Value (TWD)", fontsize=10, color="#334155")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=25)

    ax.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
    ax.margins(x=0.14)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"已輸出淨值對照圖：{output_path}")
    return True


def load_history_files(folder: str) -> list[tuple[str, pd.DataFrame]]:
    """掃描並讀取 history/ 內所有 picks_YYYY-MM-DD.csv 歷史快照"""
    pattern = os.path.join(folder, "picks_*.csv")
    files = sorted(glob.glob(pattern))
    snapshots = []
    for f in files:
        m = re.search(r"picks_(\d{4}-\d{2}-\d{2})\.csv$", os.path.basename(f))
        if not m:
            continue
        dt_str = m.group(1)
        df = pd.read_csv(f, dtype={"代號": str})
        snapshots.append((dt_str, df))
    return snapshots


def to_yf_ticker(code: str, market: str) -> str:
    """轉換為 Yahoo Finance 台股代碼格式"""
    code = str(code).strip()
    market = str(market).strip()
    if market == "上櫃":
        return f"{code}.TWO"
    return f"{code}.TW"


def _fetch_single_adj_close(ticker: str, start_ts: int, end_ts: int) -> pd.Series:
    """透過 Yahoo v8 Chart API 抓取單檔還原收盤價（adjclose），避開 curl_cffi 連線異常"""
    encoded = quote(ticker, safe="")
    urls = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?period1={start_ts}&period2={end_ts}&interval=1d",
        f"https://query2.finance.yahoo.com/v8/finance/chart/{encoded}?period1={start_ts}&period2={end_ts}&interval=1d",
    ]
    for attempt in range(3):
        try:
            resp = _YF_SESSION.get(urls[attempt % 2], timeout=12)
            if resp.status_code != 200:
                time.sleep(0.3)
                continue
            results = resp.json().get("chart", {}).get("result")
            if not results:
                return pd.Series(dtype=float)
            res = results[0]
            timestamps = res.get("timestamp")
            if not timestamps:
                return pd.Series(dtype=float)
            indicators = res.get("indicators", {})
            adj_list = indicators.get("adjclose") or []
            adj_vals = adj_list[0].get("adjclose") if adj_list else None
            raw_vals = (indicators.get("quote") or [{}])[0].get("close")
            close_vals = adj_vals if (adj_vals and any(v is not None for v in adj_vals)) else raw_vals
            if not close_vals:
                return pd.Series(dtype=float)
            tz_name = res.get("meta", {}).get("exchangeTimezoneName", "Asia/Taipei")
            idx = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(tz_name).normalize().tz_localize(None)
            s = pd.Series(pd.to_numeric(close_vals, errors="coerce"), index=idx).dropna()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if not s.empty:
                return s
        except Exception:
            time.sleep(0.4)
    return pd.Series(dtype=float)


def fetch_close_table(tickers: list[str], start_date: str) -> pd.DataFrame:
    """高速下載多檔歷史還原收盤價（優先使用 Yahoo v8 Chart API，失敗時降級 yfinance）"""
    if not tickers:
        return pd.DataFrame()
    start_dt = pd.to_datetime(start_date) - pd.Timedelta(days=10)
    start_ts = int(start_dt.timestamp())
    end_ts = int((pd.Timestamp.now() + pd.Timedelta(days=2)).timestamp())

    series_map: dict[str, pd.Series] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(tickers))) as pool:
        fut_map = {
            pool.submit(_fetch_single_adj_close, tk, start_ts, end_ts): tk
            for tk in tickers
        }
        for fut in as_completed(fut_map):
            tk = fut_map[fut]
            try:
                s = fut.result()
                if not s.empty:
                    series_map[tk] = s
            except Exception:
                continue

    if series_map:
        close_df = pd.DataFrame(series_map).sort_index()
        return close_df.ffill()

    # 備援降級：使用 yfinance
    raw = yf.download(tickers, start=start_dt.strftime("%Y-%m-%d"), auto_adjust=True, progress=False, threads=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        close_df = raw["Close"].copy()
    else:
        close_df = raw[["Close"]].copy()
        close_df.columns = [tickers[0]]
    if getattr(close_df.index, "tz", None) is not None:
        close_df.index = close_df.index.tz_localize(None)
    return close_df.ffill()


def get_price_on_or_after(series: pd.Series, target_dt: pd.Timestamp):
    """取得目標日期當日或之後最近一個交易日的還原收盤價"""
    s = series.dropna()
    if s.empty:
        return np.nan, None
    sub = s[s.index >= target_dt]
    if not sub.empty:
        return float(sub.iloc[0]), sub.index[0]
    return float(s.iloc[-1]), s.index[-1]


def extract_snapshot_portfolio(df: pd.DataFrame) -> tuple[dict[str, float], dict[str, dict], float]:
    """從單期 CSV 萃取各標的權重、中繼資料與大盤倉位層級（0.0 / 0.5 / 1.0）"""
    total_budget = float(pd.to_numeric(df.get("預估投入(元)", 0), errors="coerce").fillna(0).sum())
    if total_budget <= 0:
        total_budget = INITIAL_CAPITAL

    weights: dict[str, float] = {}
    meta: dict[str, dict] = {}
    core_weight = 0.0

    for _, r in df.iterrows():
        code = str(r.get("代號", "")).strip()
        role = str(r.get("部位角色", "")).strip()
        amt = float(pd.to_numeric(r.get("預估投入(元)", 0), errors="coerce") or 0.0)
        shares = float(pd.to_numeric(r.get("建議零股股數", 0), errors="coerce") or 0.0)
        if code == "TWD" or role.startswith("觀察") or shares <= 0 or amt <= 0:
            continue
        tk = to_yf_ticker(code, str(r.get("市場", "")))
        w = amt / total_budget
        weights[tk] = w
        if tk == "0050.TW":
            core_weight = w
        meta[tk] = {
            "代號": code,
            "名稱": str(r.get("名稱", "")),
            "市場": str(r.get("市場", "")),
            "角色": role,
            "CSV收盤價": float(pd.to_numeric(r.get("收盤價", np.nan), errors="coerce")),
        }

    # 依 0050 核心權重或總倉位推斷當期主開關層級（0.0 空手 / 0.5 半倉 / 1.0 滿倉）
    invested = sum(weights.values())
    if invested <= 0.01:
        regime_scale = 0.0
    elif core_weight >= 0.35 or invested >= 0.70:
        regime_scale = 1.0
    else:
        regime_scale = 0.5

    return weights, meta, regime_scale


def is_monthly_rebalance_week(dt: pd.Timestamp) -> bool:
    """依 v4.0 紀律判斷是否為每月 14～20 號之換股週"""
    return 14 <= dt.day <= 20


def calc_max_drawdown(values: list[float]) -> float:
    """計算淨值序列之最大回撤（MDD，回傳負百分比數值）"""
    if len(values) < 2:
        return 0.0
    arr = np.array(values, dtype=float)
    peaks = np.maximum.accumulate(arr)
    drawdowns = (arr / peaks - 1.0) * 100.0
    return float(np.min(drawdowns))


def run_performance_tracking(
    history_dir: str = HISTORY_DIR,
    output_dir: str = ".",
    rebalance_mode: str = "policy",
) -> dict:
    """執行歷史選股對帳，回傳結構化績效摘要並輸出 CSV、JSON 與淨值折線圖。

    Args:
        history_dir: 存放 picks_YYYY-MM-DD.csv 的目錄路徑。
        output_dir: 報表與圖表的輸出目錄。
        rebalance_mode:
            - "policy"（預設）：貼合 v4.0 實戰紀律，僅於每月 14～20 號換股週或
              0050 主開關切換倉位時換股，例行巡檢週續抱原持股（已觸及 20% 災難底線者轉為現金）。
            - "every"：每一份歷史快照皆依表換股對帳。
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    snapshots = load_history_files(history_dir)
    if not snapshots:
        msg = f"找不到任何存檔，請確認 '{history_dir}/picks_YYYY-MM-DD.csv' 是否存在。"
        print(msg)
        return {"ok": False, "error": msg}

    print(f"共找到 {len(snapshots)} 期歷史選股紀錄：{snapshots[0][0]} ～ {snapshots[-1][0]}（對帳模式：{rebalance_mode}）")

    # 收集所有出現過的標的 + 0050 基準
    all_tickers = {"0050.TW"}
    for _, df in snapshots:
        w_map, _, _ = extract_snapshot_portfolio(df)
        all_tickers.update(w_map.keys())

    print(f"正在向 Yahoo Finance 下載 {len(all_tickers)} 檔標的之歷史還原收盤價...")
    close_df = fetch_close_table(sorted(all_tickers), snapshots[0][0])
    if close_df.empty or "0050.TW" not in close_df.columns:
        msg = "無法取得歷史收盤價，請稍後再試。"
        print(msg)
        return {"ok": False, "error": msg}

    latest_market_dt = close_df["0050.TW"].dropna().index[-1]
    print(f"最新市場收盤日期：{latest_market_dt.strftime('%Y-%m-%d')}\n")

    period_records = []
    stock_records = []

    equity = 1.0
    bench_equity = 1.0
    total_fee_drag = 0.0
    prev_weights: dict[str, float] = {}
    prev_meta: dict[str, dict] = {}
    prev_regime_scale = None
    stopped_out_tickers: set[str] = set()

    curve_points = [
        {
            "Date": pd.to_datetime(snapshots[0][0]),
            "Strategy": INITIAL_CAPITAL,
            "Bench0050": INITIAL_CAPITAL,
        }
    ]

    for i, (start_str, df) in enumerate(snapshots):
        start_dt = pd.to_datetime(start_str)
        if i < len(snapshots) - 1:
            end_dt = pd.to_datetime(snapshots[i + 1][0])
            period_tag = f"{start_str} → {snapshots[i + 1][0]}"
        else:
            if start_dt > latest_market_dt:
                end_dt = start_dt
                period_tag = f"{start_str}（待開盤｜對齊 {latest_market_dt.strftime('%Y-%m-%d')}）"
            else:
                end_dt = latest_market_dt
                period_tag = f"{start_str} → {latest_market_dt.strftime('%Y-%m-%d')} (最新)"

        snap_weights, snap_meta, curr_regime_scale = extract_snapshot_portfolio(df)

        # 判斷本期是否執行換股（貼合 v4.0 月頻換股 + 主開關切換紀律）
        if rebalance_mode == "every" or i == 0:
            do_rebalance = True
            action_note = "建倉/全換股" if i == 0 else "逐期換股"
        elif is_monthly_rebalance_week(start_dt):
            do_rebalance = True
            action_note = "月頻換股週"
        elif prev_regime_scale is not None and curr_regime_scale != prev_regime_scale:
            do_rebalance = True
            action_note = f"主開關切換({int(prev_regime_scale * 100)}%→{int(curr_regime_scale * 100)}%)"
        else:
            do_rebalance = False
            action_note = "巡檢週續抱"

        if do_rebalance:
            curr_weights = snap_weights
            curr_meta = snap_meta
            stopped_out_tickers.clear()
        else:
            # 巡檢週維持上期持股（排除上期已觸及 20% 災難底線出場之標的）
            curr_weights = {
                tk: w for tk, w in prev_weights.items() if tk not in stopped_out_tickers
            }
            curr_meta = {
                tk: m for tk, m in prev_meta.items() if tk in curr_weights
            }

        # 計算換股周轉稅費（續抱部位不重複扣費）
        all_tks = set(prev_weights.keys()) | set(curr_weights.keys())
        rebal_cost = 0.0
        for tk in all_tks:
            old_w = prev_weights.get(tk, 0.0)
            new_w = curr_weights.get(tk, 0.0)
            is_etf = tk == "0050.TW"
            sell_rate = SELL_FEE + (ETF_TAX if is_etf else STOCK_TAX)
            if new_w > old_w:
                rebal_cost += (new_w - old_w) * BUY_FEE
            elif old_w > new_w:
                rebal_cost += (old_w - new_w) * sell_rate

        # 計算當期各持股真實區間報酬（含 20% 極端災難底線模擬出場）
        period_gross_ret = 0.0
        intra_sl_cost = 0.0
        invested_weight = sum(curr_weights.values())
        picks_text = []
        next_weights_after_sl = dict(curr_weights)

        for tk, w in curr_weights.items():
            meta = curr_meta[tk]
            if tk not in close_df.columns:
                continue
            s = close_df[tk].dropna()
            entry_px, entry_dt = get_price_on_or_after(s, start_dt)
            exit_px, exit_dt = get_price_on_or_after(s, end_dt)

            if np.isnan(entry_px) or np.isnan(exit_px) or entry_px <= 0:
                continue

            # 檢查持有期間是否曾收盤跌破 20% 災難底線（僅針對衛星個股）
            hit_sl = False
            actual_exit_px = exit_px
            actual_exit_dt = exit_dt
            if tk != "0050.TW" and entry_dt is not None and exit_dt is not None:
                hold_slice = s[(s.index > entry_dt) & (s.index <= exit_dt)]
                sl_px = entry_px * (1.0 - DISASTER_SL_PCT)
                breach = hold_slice[hold_slice <= sl_px]
                if not breach.empty:
                    hit_sl = True
                    breach_dt = breach.index[0]
                    # 實戰於收盤確認跌破後隔日出場；若當日即為期末則以當日收盤價計
                    after_breach = hold_slice[hold_slice.index > breach_dt]
                    if not after_breach.empty:
                        actual_exit_dt = after_breach.index[0]
                        actual_exit_px = float(after_breach.iloc[0])
                    else:
                        actual_exit_dt = breach_dt
                        actual_exit_px = float(breach.iloc[0])
                    # 模擬期中停損賣出之手續費與證交稅，並於下期前移除該持倉
                    intra_sl_cost += w * (SELL_FEE + STOCK_TAX)
                    next_weights_after_sl.pop(tk, None)
                    stopped_out_tickers.add(tk)

            raw_ret = actual_exit_px / entry_px - 1.0
            period_gross_ret += w * raw_ret

            tag = "⚠️觸及20%底線出場" if hit_sl else ("獲利" if raw_ret > 0 else ("持平" if raw_ret == 0 else "虧損"))
            picks_text.append(f"{meta['代號']}({raw_ret * 100:+.1f}%)")

            stock_records.append(
                {
                    "期別": period_tag,
                    "操作類型": action_note,
                    "進場日": entry_dt.strftime("%Y-%m-%d") if entry_dt is not None else start_str,
                    "出場/對帳日": actual_exit_dt.strftime("%Y-%m-%d") if actual_exit_dt is not None else end_dt.strftime("%Y-%m-%d"),
                    "角色": meta["角色"],
                    "代號": meta["代號"],
                    "名稱": meta["名稱"],
                    "權重(%)": round(w * 100, 1),
                    "期初還原價": round(entry_px, 2),
                    "期末還原價": round(actual_exit_px, 2),
                    "個股報酬(%)": round(raw_ret * 100, 2),
                    "狀態": tag,
                }
            )

        period_cost = rebal_cost + intra_sl_cost
        total_fee_drag += period_cost
        period_net_ret = period_gross_ret - period_cost
        equity *= 1.0 + period_net_ret

        # 同期 0050 買進持有基準報酬
        b_entry, _ = get_price_on_or_after(close_df["0050.TW"], start_dt)
        b_exit, _ = get_price_on_or_after(close_df["0050.TW"], end_dt)
        bench_ret = (b_exit / b_entry - 1.0) if (b_entry > 0 and not np.isnan(b_exit)) else 0.0
        bench_equity *= 1.0 + bench_ret

        period_records.append(
            {
                "對帳區間": period_tag,
                "操作類型": action_note,
                "總倉位(%)": round(invested_weight * 100, 1),
                "稅費損耗(%)": round(period_cost * 100, 2),
                "策略淨報酬(%)": round(period_net_ret * 100, 2),
                "0050同期(%)": round(bench_ret * 100, 2),
                "超額Alpha(%)": round((period_net_ret - bench_ret) * 100, 2),
                "累計淨值": round(equity, 4),
                "持股表現": " | ".join(picks_text) if picks_text else "空手現金避險(0%)",
            }
        )

        prev_weights = next_weights_after_sl
        prev_meta = {tk: curr_meta[tk] for tk in next_weights_after_sl if tk in curr_meta}
        prev_regime_scale = curr_regime_scale

        curve_points.append(
            {
                "Date": end_dt,
                "Strategy": equity * INITIAL_CAPITAL,
                "Bench0050": bench_equity * INITIAL_CAPITAL,
            }
        )

    # ==========================================
    # 4. 輸出總績效統計、CSV、JSON 與淨值對照圖
    # ==========================================
    p_df = pd.DataFrame(period_records)
    s_df = pd.DataFrame(stock_records)

    total_strat_ret = (equity - 1.0) * 100.0
    total_bench_ret = (bench_equity - 1.0) * 100.0
    total_alpha = total_strat_ret - total_bench_ret
    strat_mdd = calc_max_drawdown([pt["Strategy"] for pt in curve_points])
    bench_mdd = calc_max_drawdown([pt["Bench0050"] for pt in curve_points])
    avg_exposure = float(p_df["總倉位(%)"].mean()) if not p_df.empty else 0.0

    active_periods = p_df[p_df["總倉位(%)"] > 0]
    period_win_rate = float((active_periods["策略淨報酬(%)"] > 0).mean() * 100.0) if not active_periods.empty else 0.0

    sat_stocks = s_df[s_df["代號"] != "0050"] if not s_df.empty else pd.DataFrame()
    stock_win_rate = float((sat_stocks["個股報酬(%)"] > 0).mean() * 100.0) if not sat_stocks.empty else 0.0

    print("================ 真實對帳總績效摘要 ================")
    print(f"累計對帳期數     ：{len(p_df)} 期（對帳模式：{rebalance_mode}）")
    print(f"策略累計淨報酬   ：{total_strat_ret:+.2f}%（10 萬起算 → {equity * INITIAL_CAPITAL:,.0f} 元）")
    print(f"同期 0050 報酬   ：{total_bench_ret:+.2f}%")
    print(f"累計超額 Alpha   ：{total_alpha:+.2f}%")
    print(f"最大回撤 (MDD)   ：策略 {strat_mdd:.2f}% ｜ 0050 {bench_mdd:.2f}%")
    print(f"平均總倉位       ：{avg_exposure:.1f}% ｜ 累計稅費損耗：{total_fee_drag * 100:.2f}%")
    print(f"有進場期數勝率   ：{period_win_rate:.1f}%")
    print(f"衛星個股勝率     ：{stock_win_rate:.1f}%（共 {len(sat_stocks)} 筆衛星持股紀錄）")

    best_trade = None
    worst_trade = None
    if not sat_stocks.empty:
        best_r = sat_stocks.loc[sat_stocks["個股報酬(%)"].idxmax()]
        worst_r = sat_stocks.loc[sat_stocks["個股報酬(%)"].idxmin()]
        best_trade = {
            "code": str(best_r["代號"]),
            "name": str(best_r["名稱"]),
            "return_pct": float(best_r["個股報酬(%)"]),
            "period": str(best_r["期別"]),
        }
        worst_trade = {
            "code": str(worst_r["代號"]),
            "name": str(worst_r["名稱"]),
            "return_pct": float(worst_r["個股報酬(%)"]),
            "period": str(worst_r["期別"]),
        }
        print(f"最佳衛星單筆     ：{best_trade['code']} {best_trade['name']} ({best_trade['return_pct']:+.2f}%，{best_trade['period']})")
        print(f"最差衛星單筆     ：{worst_trade['code']} {worst_trade['name']} ({worst_trade['return_pct']:+.2f}%，{worst_trade['period']})")

    print("\n--- 逐期對帳明細 ---")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)
    print(p_df.to_string(index=False))

    summary_csv = out_path / "performance_summary.csv"
    detail_csv = out_path / "performance_detail.csv"
    chart_png = out_path / "performance_chart.png"
    summary_json = out_path / "performance_summary.json"

    p_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    if not s_df.empty:
        s_df.to_csv(detail_csv, index=False, encoding="utf-8-sig")
    chart_created = plot_equity_curve(curve_points, str(chart_png))

    result = {
        "ok": True,
        "rebalance_mode": rebalance_mode,
        "periods": len(p_df),
        "date_range": f"{snapshots[0][0]} ~ {latest_market_dt.strftime('%Y-%m-%d')}",
        "strategy_return_pct": round(total_strat_ret, 2),
        "strategy_value_twd": round(equity * INITIAL_CAPITAL, 0),
        "bench_0050_return_pct": round(total_bench_ret, 2),
        "alpha_pct": round(total_alpha, 2),
        "strategy_mdd_pct": round(strat_mdd, 2),
        "bench_0050_mdd_pct": round(bench_mdd, 2),
        "avg_exposure_pct": round(avg_exposure, 1),
        "total_fee_drag_pct": round(total_fee_drag * 100.0, 2),
        "period_win_rate_pct": round(period_win_rate, 1),
        "satellite_win_rate_pct": round(stock_win_rate, 1),
        "satellite_trade_count": int(len(sat_stocks)),
        "best_trade": best_trade,
        "worst_trade": worst_trade,
        "chart_created": chart_created,
        "period_records": period_records,
    }
    summary_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已匯出對帳報表：{summary_csv}、{summary_json}" + (f" 與 {detail_csv}" if not s_df.empty else ""))
    return result


def main():
    parser = argparse.ArgumentParser(description="台股雙引擎量化策略歷史對帳工具")
    parser.add_argument("--history-dir", default=HISTORY_DIR, help="歷史 CSV 存檔資料夾（預設：history）")
    parser.add_argument("--output-dir", default=".", help="輸出報表與圖表目錄（預設：目前目錄）")
    parser.add_argument(
        "--rebalance-mode",
        choices=["policy", "every"],
        default="policy",
        help="policy=依 v4.0 月頻換股與主開關切換紀律（預設）；every=每期快照皆換股",
    )
    args = parser.parse_args()
    run_performance_tracking(
        history_dir=args.history_dir,
        output_dir=args.output_dir,
        rebalance_mode=args.rebalance_mode,
    )


if __name__ == "__main__":
    main()
