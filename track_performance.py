import os
import re
import glob
import warnings
import datetime
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def plot_equity_curve(curve_points: list[dict], output_path: str = "performance_chart.png"):
    """輸出策略真實淨值 vs 0050 對照折線圖（以 100,000 元為起點）"""
    cdf = pd.DataFrame(curve_points)
    if len(cdf) < 2:
        print("資料點不足，略過繪圖。")
        return

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    dates = cdf["Date"]
    strat = cdf["Strategy"]
    bench = cdf["Bench0050"]

    # 繪製雙線
    ax.plot(dates, strat, label="Dual-Engine Strategy (v4.0)", color="#1d4ed8", linewidth=2.4, marker="o", markersize=5)
    ax.plot(dates, bench, label="0050 Buy & Hold", color="#64748b", linewidth=2.0, linestyle="--", marker="s", markersize=4)

    # 超額報酬區間著色（領先填淺藍、落後填淺紅）
    ax.fill_between(dates, strat, bench, where=(strat >= bench), interpolate=True, color="#3b82f6", alpha=0.12)
    ax.fill_between(dates, strat, bench, where=(strat < bench), interpolate=True, color="#ef4444", alpha=0.10)

    # 基準線（初始本金 100,000 元）
    ax.axhline(100000, color="#94a3b8", linewidth=1.0, linestyle=":")

    # 標註最新一期數值
    last_d = dates.iloc[-1]
    last_s = strat.iloc[-1]
    last_b = bench.iloc[-1]
    ax.annotate(f"Strategy: {last_s:,.0f} ({(last_s/100000-1)*100:+.1f}%)",
                xy=(last_d, last_s), xytext=(8, 6), textcoords="offset points",
                fontsize=9, fontweight="bold", color="#1d4ed8")
    ax.annotate(f"0050: {last_b:,.0f} ({(last_b/100000-1)*100:+.1f}%)",
                xy=(last_d, last_b), xytext=(8, -12), textcoords="offset points",
                fontsize=9, fontweight="bold", color="#475569")

    # 座標軸與標題樣式
    ax.set_title("Real-Time Equity Curve: Dual-Engine Strategy vs 0050", fontsize=13, fontweight="bold", color="#0f172a", pad=12)
    ax.set_ylabel("Portfolio Value (TWD)", fontsize=10, color="#334155")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=25)

    ax.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
    ax.margins(x=0.12)  # 右側留白給最新數值標籤

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"已輸出淨值對照圖：{output_path}")
warnings.filterwarnings("ignore")

# ==========================================
# 1. 對帳參數設定
# ==========================================
HISTORY_DIR = "history"          # 存放每週 CSV 的資料夾
BUY_FEE = 0.001425               # 買進手續費 0.1425%
SELL_FEE = 0.001425              # 賣出手續費 0.1425%
STOCK_TAX = 0.003                # 個股證交稅 0.3%
ETF_TAX = 0.001                  # ETF (0050) 證交稅 0.1%
DISASTER_SL_PCT = 0.20           # 20% 災難底線檢查

# ==========================================
# 2. 掃描並讀取 history/ 內所有 CSV
# ==========================================
def load_history_files(folder: str):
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
    code = str(code).strip()
    market = str(market).strip()
    if market == "上櫃":
        return f"{code}.TWO"
    return f"{code}.TW"


def fetch_close_table(tickers: list[str], start_date: str) -> pd.DataFrame:
    """批次下載還原收盤價並相容新版 yfinance MultiIndex"""
    if not tickers:
        return pd.DataFrame()
    start_dt = (pd.to_datetime(start_date) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    raw = yf.download(tickers, start=start_dt, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        close_df = raw["Close"].copy()
    else:
        # 只有單一標的時轉成 DataFrame
        close_df = raw[["Close"]].copy()
        close_df.columns = [tickers[0]]

    if getattr(close_df.index, "tz", None) is not None:
        close_df.index = close_df.index.tz_localize(None)
    return close_df.ffill()


def get_price_on_or_after(series: pd.Series, target_dt: pd.Timestamp):
    s = series.dropna()
    if s.empty:
        return np.nan, None
    sub = s[s.index >= target_dt]
    if not sub.empty:
        return float(sub.iloc[0]), sub.index[0]
    return float(s.iloc[-1]), s.index[-1]


# ==========================================
# 3. 主對帳流程
# ==========================================
def main():
    snapshots = load_history_files(HISTORY_DIR)
    if not snapshots:
        print(f"找不到任何存檔，請確認 '{HISTORY_DIR}/picks_YYYY-MM-DD.csv' 是否存在。")
        return

    print(f"共找到 {len(snapshots)} 期歷史選股紀錄：{snapshots[0][0]} ～ {snapshots[-1][0]}")

    # 收集所有出現過的標的 + 0050 基準
    all_tickers = {"0050.TW"}
    for _, df in snapshots:
        for _, r in df.iterrows():
            code = str(r["代號"]).strip()
            shares = float(r.get("建議零股股數", 0) or 0)
            if code != "TWD" and shares > 0:
                all_tickers.add(to_yf_ticker(code, r["市場"]))

    print(f"正在向 Yahoo Finance 下載 {len(all_tickers)} 檔標的之歷史還原收盤價...")
    close_df = fetch_close_table(sorted(all_tickers), snapshots[0][0])
    if close_df.empty or "0050.TW" not in close_df.columns:
        print("無法取得歷史收盤價，請稍後再試。")
        return

    latest_market_dt = close_df["0050.TW"].dropna().index[-1]
    print(f"最新市場收盤日期：{latest_market_dt.strftime('%Y-%m-%d')}\n")

    period_records = []
    stock_records = []

    equity = 1.0
    bench_equity = 1.0
    prev_weights = {}  # {ticker: weight}
curve_points = [{"Date": pd.to_datetime(snapshots[0][0]), "Strategy": 100000.0, "Bench0050": 100000.0}]
    for i, (start_str, df) in enumerate(snapshots):
        start_dt = pd.to_datetime(start_str)
        if i < len(snapshots) - 1:
            end_dt = pd.to_datetime(snapshots[i + 1][0])
            period_tag = f"{start_str} → {snapshots[i + 1][0]}"
        else:
            end_dt = latest_market_dt
            period_tag = f"{start_str} → {latest_market_dt.strftime('%Y-%m-%d')} (最新)"

        # 計算當期各標的權重（含現金）
        total_budget = float(df["預估投入(元)"].sum())
        if total_budget <= 0:
            total_budget = 100000.0

        curr_weights = {}
        curr_meta = {}
        for _, r in df.iterrows():
            code = str(r["代號"]).strip()
            amt = float(r.get("預估投入(元)", 0) or 0)
            shares = float(r.get("建議零股股數", 0) or 0)
            if code == "TWD" or shares <= 0 or amt <= 0:
                continue
            tk = to_yf_ticker(code, r["市場"])
            curr_weights[tk] = amt / total_budget
            curr_meta[tk] = {
                "代號": code,
                "名稱": str(r["名稱"]),
                "市場": str(r["市場"]),
                "角色": str(r["部位角色"]),
                "CSV收盤價": float(r["收盤價"]),
            }

        # 計算換股周轉稅費（續抱部位不重複扣費）
        all_tks = set(prev_weights.keys()) | set(curr_weights.keys())
        rebal_cost = 0.0
        for tk in all_tks:
            old_w = prev_weights.get(tk, 0.0)
            new_w = curr_weights.get(tk, 0.0)
            is_etf = (tk == "0050.TW")
            sell_rate = SELL_FEE + (ETF_TAX if is_etf else STOCK_TAX)
            if new_w > old_w:
                rebal_cost += (new_w - old_w) * BUY_FEE
            elif old_w > new_w:
                rebal_cost += (old_w - new_w) * sell_rate

        # 計算當期各持股真實區間報酬
        period_gross_ret = 0.0
        invested_weight = sum(curr_weights.values())
        picks_text = []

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
            if tk != "0050.TW" and entry_dt is not None and exit_dt is not None:
                hold_slice = s[(s.index > entry_dt) & (s.index <= exit_dt)]
                sl_px = entry_px * (1.0 - DISASTER_SL_PCT)
                if not hold_slice.empty and (hold_slice <= sl_px).any():
                    hit_sl = True

            raw_ret = exit_px / entry_px - 1.0
            period_gross_ret += w * raw_ret

            tag = "⚠️觸及20%底線" if hit_sl else ("獲利" if raw_ret > 0 else "虧損")
            picks_text.append(f"{meta['代號']}({raw_ret*100:+.1f}%)")

            stock_records.append({
                "期別": period_tag,
                "進場日": entry_dt.strftime("%Y-%m-%d") if entry_dt else start_str,
                "出場/對帳日": exit_dt.strftime("%Y-%m-%d") if exit_dt else end_dt.strftime("%Y-%m-%d"),
                "角色": meta["角色"],
                "代號": meta["代號"],
                "名稱": meta["名稱"],
                "權重(%)": round(w * 100, 1),
                "期初還原價": round(entry_px, 2),
                "期末還原價": round(exit_px, 2),
                "個股報酬(%)": round(raw_ret * 100, 2),
                "狀態": tag,
            })

        period_net_ret = period_gross_ret - rebal_cost
        equity *= (1.0 + period_net_ret)

        # 同期 0050 買進持有基準報酬
        b_entry, _ = get_price_on_or_after(close_df["0050.TW"], start_dt)
        b_exit, _ = get_price_on_or_after(close_df["0050.TW"], end_dt)
        bench_ret = (b_exit / b_entry - 1.0) if (b_entry > 0 and not np.isnan(b_exit)) else 0.0
        bench_equity *= (1.0 + bench_ret)

        period_records.append({
            "對帳區間": period_tag,
            "總倉位(%)": round(invested_weight * 100, 1),
            "稅費損耗(%)": round(rebal_cost * 100, 2),
            "策略淨報酬(%)": round(period_net_ret * 100, 2),
            "0050同期(%)": round(bench_ret * 100, 2),
            "超額Alpha(%)": round((period_net_ret - bench_ret) * 100, 2),
            "累計淨值": round(equity, 4),
            "持股表現": " | ".join(picks_text) if picks_text else "空手現金避險(0%)",
        })

        prev_weights = curr_weights
curve_points.append({"Date": end_dt, "Strategy": equity * 100000.0, "Bench0050": bench_equity * 100000.0})
    # ==========================================
    # 4. 輸出總績效統計與匯出 CSV
    # ==========================================
    p_df = pd.DataFrame(period_records)
    s_df = pd.DataFrame(stock_records)

    total_strat_ret = (equity - 1.0) * 100
    total_bench_ret = (bench_equity - 1.0) * 100
    total_alpha = total_strat_ret - total_bench_ret

    active_periods = p_df[p_df["總倉位(%)"] > 0]
    period_win_rate = (active_periods["策略淨報酬(%)"] > 0).mean() * 100 if not active_periods.empty else 0.0

    sat_stocks = s_df[s_df["代號"] != "0050"] if not s_df.empty else pd.DataFrame()
    stock_win_rate = (sat_stocks["個股報酬(%)"] > 0).mean() * 100 if not sat_stocks.empty else 0.0

    print("================ 真實對帳總績效摘要 ================")
    print(f"累計對帳期數     ：{len(p_df)} 期")
    print(f"策略累計淨報酬   ：{total_strat_ret:+.2f}%（假設 10 萬起跳 → {equity * 100000:,.0f} 元）")
    print(f"同期 0050 報酬   ：{total_bench_ret:+.2f}%")
    print(f"累計超額 Alpha   ：{total_alpha:+.2f}%")
    print(f"有進場期數勝率   ：{period_win_rate:.1f}%")
    print(f"衛星個股勝率     ：{stock_win_rate:.1f}%（共 {len(sat_stocks)} 筆衛星持股紀錄）")

    if not sat_stocks.empty:
        best_r = sat_stocks.loc[sat_stocks["個股報酬(%)"].idxmax()]
        worst_r = sat_stocks.loc[sat_stocks["個股報酬(%)"].idxmin()]
        print(f"最佳衛星單筆     ：{best_r['代號']} {best_r['名稱']} ({best_r['個股報酬(%)']:+.2f}%，{best_r['期別']})")
        print(f"最差衛星單筆     ：{worst_r['代號']} {worst_r['名稱']} ({worst_r['個股報酬(%)']:+.2f}%，{worst_r['期別']})")

    print("\n--- 逐期對帳明細 ---")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    print(p_df.to_string(index=False))

    p_df.to_csv("performance_summary.csv", index=False, encoding="utf-8-sig")
    if not s_df.empty:
        s_df.to_csv("performance_detail.csv", index=False, encoding="utf-8-sig")
    print("\n已匯出對帳報表：performance_summary.csv 與 performance_detail.csv")
plot_equity_curve(curve_points, "performance_chart.png")

if __name__ == "__main__":
    main()
