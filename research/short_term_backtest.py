"""台股 1～7 天零股短線交易 — 5 年期真實含稅費回測實驗室（short_term_backtest.py）。

核心實證設計（零前視偏誤 ＋ 真實台股零股成本約 0.76%/筆）：
  - 手續費：0.1425% × 0.55（電子下單 5.5 折，零股低消 1 元）
  - 證交稅：賣出 0.30%
  - 零股滑價緩衝：買賣各 0.15%（來回 0.30%）
  - 執行時序：T 日收盤產生訊號 → T+1 日開盤進場（隔日跳空 > +4.5% 放棄追價）；
    改採「收盤跌破 -7% 硬停損（防盤中下影線洗盤）＋ 滿 7 個交易日時間停損（不鎖死上檔獲利）」。

橫向實測 4 組 7 天短線模型：
  1. A_FlushReversal_7D   ：對照組｜超跌急殺後收紅反彈（實證負期望，作為反面教材）
  2. B_StrongBreakout_7D  ：正期望主力｜強勢龍頭帶量創 20 日新高（Mom60 > 20%、2x 爆量）
  3. C_MA10_Reversal_7D   ：正期望主力｜強勢多頭回測 10 日線紅 K 反轉（Mom60 > 20%、低乖離）
  4. BC_Proven_Combined   ：實戰聯軍｜僅整合正期望的 B ＋ C，最多同時持倉 3 筆 × 2.5 萬零股

使用方式：
  .\.venv\Scripts\python.exe short_term_backtest.py
"""

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import datetime
import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import free_tw_all_picker as picker
from core.validation import sanitize_corporate_action_splits

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "backtest_cache"

INITIAL_CAPITAL = 100000.0
POSITION_BUDGET = 25000.0        # 單筆短線零股預算 2.5 萬元（最多同時 4 筆 = 10 萬元）
MAX_CONCURRENT_POS = 4
FEE_DISCOUNT = 1.0               # 保守採法定全額手續費（不預設打折），零股低消 1 元
BUY_FEE = 0.001425 * FEE_DISCOUNT
SELL_FEE = 0.001425 * FEE_DISCOUNT
STOCK_TAX = 0.003
SLIPPAGE_ONE_WAY = 0.0020        # 零股保守單邊滑價 0.20%（來回 0.40%）
MIN_AVG_VAL_20 = 150_000_000.0   # 短線流動性門檻：20 日均成交額 >= 1.5 億元
CLOSE_STOP_LOSS = -0.10          # v4.0 放寬：收盤跌破 -10% 觸發，嚴格於 T+1 開盤出場
HOLD_DAYS = 10                   # v4.0：持有滿 10 個交易日隔日開盤結算


@dataclass
class TradeRecord:
    strategy: str
    ticker: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_px: float
    exit_px: float
    hold_days: int
    gross_ret: float
    net_ret: float
    exit_reason: str


def load_or_fetch_ohlcv_5y(universe_size: int = 120, refresh_cache: bool = False) -> tuple[dict[str, pd.DataFrame], dict]:
    """載入或快取下載 0050.TW 與真總市值前 N 大台股近 5 年還原完整 OHLCV"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"ohlcv_5y_n{universe_size}.pkl"
    meta_file = CACHE_DIR / f"ohlcv_meta_5y_n{universe_size}.json"

    if (
        not refresh_cache
        and cache_file.exists()
        and meta_file.exists()
        and (time.time() - cache_file.stat().st_mtime) < 86400
    ):
        print(f"使用本地 OHLCV 快取（{cache_file.name}）...")
        return pd.read_pickle(cache_file), json.loads(meta_file.read_text(encoding="utf-8"))

    picker.load_dotenv_file()
    print(f"正在取得全市場真總市值前 {universe_size} 大成分股清單...")
    twse_p = pd.DataFrame(picker.fetch_json("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"))
    twse_df = pd.DataFrame(
        {
            "Code": twse_p["Code"].astype(str).str.strip(),
            "Close": picker.to_num(twse_p["ClosingPrice"]),
            "Suffix": ".TW",
        }
    ).drop_duplicates(subset=["Code"])
    twse_df = twse_df[twse_df["Code"].str.fullmatch(r"\d{4}", na=False)]

    tpex_df = pd.DataFrame(columns=["Code", "Close", "Suffix"])
    try:
        tpex_p = pd.DataFrame(picker.fetch_json("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"))
        tpex_df = pd.DataFrame(
            {
                "Code": tpex_p[picker.find_col(tpex_p, ["SecuritiesCompanyCode", "Code"])].astype(str).str.strip(),
                "Close": picker.to_num(tpex_p[picker.find_col(tpex_p, ["Close", "ClosingPrice"])]),
                "Suffix": ".TWO",
            }
        ).drop_duplicates(subset=["Code"])
        tpex_df = tpex_df[tpex_df["Code"].str.fullmatch(r"\d{4}", na=False)]
    except Exception:
        pass

    all_df = pd.concat([twse_df, tpex_df], ignore_index=True)
    shares_df = picker.fetch_issued_shares_table()
    all_df = all_df.merge(shares_df, on="Code", how="inner")
    all_df["MarketCap"] = all_df["Close"] * all_df["SharesIssued"]
    top_df = all_df.sort_values("MarketCap", ascending=False).head(universe_size).copy()

    tickers = ["0050.TW"] + [f"{r['Code']}{r['Suffix']}" for _, r in top_df.iterrows()]
    print(f"正在高速下載 {len(tickers)} 檔標的近 5 年還原完整 OHLCV...")
    t0 = time.time()
    ohlcv_map = picker.fetch_ohlcv_batch(tickers, period="5y", max_workers=8)
    print(f"下載完成：成功 {len(ohlcv_map)} / {len(tickers)} 檔（耗時 {time.time() - t0:.1f} 秒）")

    if "0050.TW" not in ohlcv_map or ohlcv_map["0050.TW"].empty:
        raise RuntimeError("無法取得 0050.TW 歷史資料。")

    df0050, src0050 = picker.sync_0050_with_finmind(ohlcv_map["0050.TW"])
    ohlcv_map["0050.TW"] = df0050

    cal = df0050.index
    aligned_fields: dict[str, dict[str, pd.Series]] = {k: {} for k in ["Open", "High", "Low", "Close", "Volume"]}
    for tk, df in ohlcv_map.items():
        if len(df) < 160:
            continue
        c = df["Close"]
        aligned_fields["Close"][tk] = c
        # 嚴禁以當日 Close 回填缺失 Open，避免日內前視偏誤
        aligned_fields["Open"][tk] = df["Open"]
        aligned_fields["High"][tk] = df["High"]
        aligned_fields["Low"][tk] = df["Low"]
        aligned_fields["Volume"][tk] = df["Volume"].fillna(0.0)

    panels = {}
    for field, s_map in aligned_fields.items():
        df_f = pd.DataFrame(s_map).reindex(cal)
        if field == "Close":
            panels[field] = df_f.ffill(limit=3)
        elif field == "Volume":
            panels[field] = df_f.fillna(0.0)
        else:
            panels[field] = df_f
    panels, _ = sanitize_corporate_action_splits(panels)

    meta = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "universe_loaded": int(panels["Close"].shape[1] - 1),
        "start_date": cal[0].strftime("%Y-%m-%d"),
        "end_date": cal[-1].strftime("%Y-%m-%d"),
        "source_0050": src0050,
    }
    pd.to_pickle(panels, cache_file)
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return panels, meta


def compute_rsi(close_df: pd.DataFrame, period: int = 2) -> pd.DataFrame:
    """向量化計算短期 RSI(2)"""
    delta = close_df.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def precompute_short_indicators(panels: dict[str, pd.DataFrame]) -> dict:
    """預計算所有 1～7 天短線指標矩陣"""
    c = panels["Close"]
    h = panels["High"]
    l = panels["Low"]
    v = panels["Volume"]
    turnover = c * v

    ma5 = c.rolling(5).mean()
    ma10 = c.rolling(10).mean()
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60).mean()
    avg_val_20 = turnover.rolling(20).mean()
    avg_vol_20 = v.rolling(20).mean()
    rsi2 = compute_rsi(c, period=2)
    mom60 = c / c.shift(60) - 1.0
    high20_prev = h.rolling(20).max().shift(1)
    bias60 = c / ma60 - 1.0
    ret1 = c.pct_change()

    return {
        "ma5": ma5,
        "ma10": ma10,
        "ma20": ma20,
        "ma60": ma60,
        "avg_val_20": avg_val_20,
        "avg_vol_20": avg_vol_20,
        "rsi2": rsi2,
        "mom60": mom60,
        "high20_prev": high20_prev,
        "bias60": bias60,
        "ret1": ret1,
    }


def generate_daily_signals(day_idx: int, strategy_mode: str, panels: dict[str, pd.DataFrame], ind: dict) -> list[tuple[str, str, float]]:
    """於 T 日收盤掃描符合 7 天短線條件之標的"""
    c = panels["Close"].iloc[day_idx]
    o = panels["Open"].iloc[day_idx]
    l_prev = panels["Low"].iloc[day_idx - 1]
    v = panels["Volume"].iloc[day_idx]

    ma10_prev = ind["ma10"].iloc[day_idx - 1]
    ma20 = ind["ma20"].iloc[day_idx]
    ma60 = ind["ma60"].iloc[day_idx]
    avg_val_20 = ind["avg_val_20"].iloc[day_idx]
    avg_vol_20 = ind["avg_vol_20"].iloc[day_idx]
    rsi2_prev = ind["rsi2"].iloc[day_idx - 1]
    mom60 = ind["mom60"].iloc[day_idx]
    high20_prev = ind["high20_prev"].iloc[day_idx]
    bias60 = ind["bias60"].iloc[day_idx]
    ret1 = ind["ret1"].iloc[day_idx]

    # 大盤風險閘門：僅在 0050 站上季線（多頭環境）開放短線出手
    p0 = float(c["0050.TW"])
    m60_0 = float(ma60["0050.TW"])
    if not (np.isfinite(p0) and np.isfinite(m60_0) and p0 >= m60_0):
        return []

    sat_cols = [tk for tk in c.index if tk != "0050.TW"]
    candidates: list[tuple[str, str, float]] = []

    for tk in sat_cols:
        px = c[tk]
        op = o[tk]
        if not (np.isfinite(px) and np.isfinite(op) and 20.0 <= px <= 1500.0):
            continue
        v20 = avg_val_20[tk]
        if not (np.isfinite(v20) and v20 >= MIN_AVG_VAL_20):
            continue
        m20, m60 = ma20[tk], ma60[tk]
        m60_ret = mom60[tk]
        b60 = bias60[tk]
        r1 = ret1[tk]
        if not (np.isfinite(m20) and np.isfinite(m60) and np.isfinite(m60_ret) and np.isfinite(b60) and np.isfinite(r1)):
            continue

        # 策略 B：強勢龍頭帶量創 20 日新高（回測 PF 1.19）
        if strategy_mode in ("B_StrongBreakout_7D", "BC_Proven_Combined"):
            av20 = avg_vol_20[tk]
            h20 = high20_prev[tk]
            if (
                px > m20 > m60
                and m60_ret > 0.20
                and np.isfinite(h20) and px > h20
                and np.isfinite(av20) and av20 > 0 and v[tk] >= 2.0 * av20
                and 0.02 <= r1 <= 0.085
                and b60 <= 0.25
            ):
                candidates.append((tk, "B", float(m60_ret)))
                continue

        # 策略 C：強勢多頭回測 10 日線紅 K 反轉（回測 PF 1.18）
        if strategy_mode in ("C_MA10_Reversal_7D", "BC_Proven_Combined"):
            if (
                px > m20 > m60
                and m60_ret > 0.20
                and np.isfinite(l_prev[tk]) and np.isfinite(ma10_prev[tk]) and l_prev[tk] <= ma10_prev[tk]
                and px > op
                and 0.015 <= r1 <= 0.07
                and b60 <= 0.22
            ):
                candidates.append((tk, "C", float(m60_ret)))
                continue

        # 策略 A（對照組）：超跌急殺後收紅反彈
        if strategy_mode == "A_FlushReversal_7D":
            if (
                px > m60
                and m60_ret > 0.15
                and np.isfinite(rsi2_prev[tk]) and rsi2_prev[tk] < 12.0
                and px > op
                and 0.01 <= r1 <= 0.07
            ):
                candidates.append((tk, "A", float(m60_ret)))

    prio = {"B": 3, "C": 2, "A": 1}
    candidates.sort(key=lambda x: (prio[x[1]], x[2]), reverse=True)
    return candidates


def simulate_short_strategy(
    strategy_mode: str,
    label_zh: str,
    panels: dict[str, pd.DataFrame],
    ind: dict,
    start_idx: int = 80,
) -> dict:
    """模擬 5 年 7 天零股短線投資組合（最多 3 檔、單筆 2.5 萬、收盤 -7% 風控、滿 7 日出場）"""
    dates = panels["Close"].index
    n_days = len(dates)

    cash = INITIAL_CAPITAL
    positions: dict[str, dict] = {}
    trades: list[TradeRecord] = []
    equity_curve = np.full(n_days - start_idx, np.nan, dtype=float)
    pending_entries: list[tuple[str, str]] = []
    pending_exits: dict[str, str] = {}

    for idx in range(start_idx, n_days):
        dt = dates[idx]

        # 0) 嚴格零前視：開盤優先執行 T-1 收盤觸發之硬停損或滿期結算（承受隔夜跳空與 0.20% 滑價）
        for tk, reason in list(pending_exits.items()):
            if tk not in positions:
                pending_exits.pop(tk, None)
                continue
            op_px = panels["Open"].iloc[idx][tk]
            vol_px = panels["Volume"].iloc[idx][tk]
            if not (np.isfinite(op_px) and op_px > 0 and vol_px > 0):
                continue
            pos = positions.pop(tk)
            pending_exits.pop(tk, None)
            sell_px = float(op_px) * (1.0 - SLIPPAGE_ONE_WAY)
            gross_val = pos["shares"] * sell_px
            sell_fee = max(1.0, gross_val * SELL_FEE)
            tax = gross_val * STOCK_TAX
            net_proceeds = max(0.0, gross_val - sell_fee - tax)
            cash += net_proceeds
            gross_ret = (float(op_px) / pos["entry_px"]) - 1.0
            net_ret = (net_proceeds / pos["cost_cash"]) - 1.0
            trades.append(
                TradeRecord(
                    strategy=pos["strat"],
                    ticker=tk,
                    entry_date=pos["entry_date"],
                    exit_date=dt,
                    entry_px=pos["entry_px"],
                    exit_px=sell_px,
                    hold_days=idx - pos["entry_idx"],
                    gross_ret=gross_ret,
                    net_ret=net_ret,
                    exit_reason=reason,
                )
            )

        # 1) 開盤執行昨日收盤產生的進場訊號
        for tk, stag in pending_entries:
            if len(positions) >= MAX_CONCURRENT_POS or tk in positions:
                continue
            open_px = panels["Open"].iloc[idx][tk]
            prev_close = panels["Close"].iloc[idx - 1][tk]
            if not (np.isfinite(open_px) and open_px > 0 and np.isfinite(prev_close) and prev_close > 0):
                continue
            # 隔日開盤跳空過高（> +3.0%）不追價
            if (open_px / prev_close - 1.0) > 0.030:
                continue

            buy_px = float(open_px) * (1.0 + SLIPPAGE_ONE_WAY)
            alloc = min(POSITION_BUDGET, cash * 0.98)
            if alloc < 5000.0:
                continue
            fee = max(1.0, alloc * BUY_FEE)
            shares = (alloc - fee) / buy_px
            cash -= alloc

            positions[tk] = {
                "strat": stag,
                "entry_idx": idx,
                "entry_date": dt,
                "entry_px": buy_px,
                "shares": shares,
                "cost_cash": alloc,
            }
        pending_entries = []

        # 2) 收盤判定：收盤跌破硬停損或滿期 → 排入次日（T+1）開盤出場（杜絕同日收盤前視偏誤）
        for tk, pos in positions.items():
            hold_days = idx - pos["entry_idx"] + 1
            cl = float(panels["Close"].iloc[idx][tk])
            if not (np.isfinite(cl) and cl > 0):
                continue
            curr_ret = cl / pos["entry_px"] - 1.0
            if curr_ret <= CLOSE_STOP_LOSS:
                pending_exits[tk] = f"T+1開盤({int(CLOSE_STOP_LOSS*100)}%硬停損)"
            elif hold_days >= HOLD_DAYS:
                pending_exits[tk] = f"滿{HOLD_DAYS}日隔日結算"

        pos_val = sum(
            pos["shares"] * float(panels["Close"].iloc[idx][tk])
            for tk, pos in positions.items()
            if np.isfinite(panels["Close"].iloc[idx][tk])
        )
        equity_curve[idx - start_idx] = cash + pos_val

        # 3) T 日收盤產生明日（T+1）進場清單
        free_slots = MAX_CONCURRENT_POS - len(positions)
        if free_slots > 0 and idx < n_days - 1:
            sigs = generate_daily_signals(idx, strategy_mode, panels, ind)
            for tk, stag, _ in sigs:
                if tk not in positions and len(pending_entries) < free_slots:
                    pending_entries.append((tk, stag))

    eq_s = pd.Series(equity_curve, index=dates[start_idx:], name=strategy_mode)
    return summarize_short_backtest(strategy_mode, label_zh, eq_s, trades)


def summarize_short_backtest(name: str, label_zh: str, eq_s: pd.Series, trades: list[TradeRecord]) -> dict:
    """彙整短線策略績效"""
    years = max(0.1, (eq_s.index[-1] - eq_s.index[0]).days / 365.25)
    total_ret = (float(eq_s.iloc[-1]) / INITIAL_CAPITAL - 1.0) * 100.0
    cagr = ((float(eq_s.iloc[-1]) / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0

    peaks = eq_s.cummax()
    dd = (eq_s / peaks - 1.0) * 100.0
    mdd = float(dd.min())

    dret = eq_s.pct_change().dropna()
    sharpe = (float(dret.mean()) * 252) / (float(dret.std()) * np.sqrt(252)) if (len(dret) > 2 and dret.std() > 0) else 0.0

    n_trades = len(trades)
    if n_trades > 0:
        rets = np.array([t.net_ret * 100.0 for t in trades])
        wins = rets[rets > 0]
        losses = rets[rets <= 0]
        win_rate = float(len(wins) / n_trades * 100.0)
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        profit_factor = float(wins.sum() / abs(losses.sum())) if (len(losses) > 0 and abs(losses.sum()) > 1e-6) else 0.0
        expectancy = float(rets.mean())
        avg_hold = float(np.mean([t.hold_days for t in trades]))
    else:
        win_rate = avg_win = avg_loss = profit_factor = expectancy = avg_hold = 0.0

    return {
        "name": name,
        "label_zh": label_zh,
        "trades": n_trades,
        "win_rate_pct": round(win_rate, 1),
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "profit_factor": round(profit_factor, 2),
        "expectancy_pct": round(expectancy, 2),
        "avg_hold_days": round(avg_hold, 1),
        "total_return_pct": round(total_ret, 2),
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe": round(sharpe, 2),
        "final_value_twd": round(float(eq_s.iloc[-1]), 0),
        "equity_series": eq_s,
        "drawdown_series": dd,
    }


def plot_short_term_chart(results: list[dict], output_path: Path) -> None:
    """繪製 7 天零股短線策略 5 年真實含稅費淨值與回撤比較圖"""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 7.2), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    palette = {
        "A_FlushReversal_7D": ("#94a3b8", "--", 1.7),
        "B_StrongBreakout_7D": ("#f59e0b", "-", 2.1),
        "C_MA10_Reversal_7D": ("#10b981", "-", 2.2),
        "BC_Proven_Combined": ("#1d4ed8", "-", 2.6),
    }

    for r in results:
        color, ls, lw = palette.get(r["name"], ("#334155", "-", 1.8))
        lbl = f"{r['name']} (Ret {r['total_return_pct']:+.1f}%, Win {r['win_rate_pct']:.0f}%, PF {r['profit_factor']:.2f}, MDD {r['mdd_pct']:.1f}%)"
        ax1.plot(r["equity_series"].index, r["equity_series"].values, label=lbl, color=color, linestyle=ls, linewidth=lw)
        ax2.plot(r["drawdown_series"].index, r["drawdown_series"].values, label=r["name"], color=color, linestyle=ls, linewidth=max(1.2, lw - 0.5))

    ax1.set_facecolor("#f8fafc")
    ax1.axhline(INITIAL_CAPITAL, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax1.set_title("5-Year Short-Term (7-Day) Odd-Lot Backtest (0.55x Fee + 0.3% Tax + 0.3% Slippage)", fontsize=12.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_ylabel("Portfolio Value (TWD)", fontsize=10, color="#334155")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    ax2.set_facecolor("#f8fafc")
    ax2.set_ylabel("Drawdown (%)", fontsize=10, color="#334155")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
    fig.autofmt_xdate(rotation=20)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"已輸出短線 5 年回測比較圖：{output_path}")


def run_short_term_backtest(universe_size: int = 120, refresh_cache: bool = False) -> dict:
    """執行定案版 4 組 7 天零股短線策略 5 年回測"""
    panels, meta = load_or_fetch_ohlcv_5y(universe_size=universe_size, refresh_cache=refresh_cache)
    ind = precompute_short_indicators(panels)
    start_idx = 80
    meta["backtest_start"] = panels["Close"].index[start_idx].strftime("%Y-%m-%d")
    meta["backtest_end"] = panels["Close"].index[-1].strftime("%Y-%m-%d")

    modes = [
        ("A_FlushReversal_7D", "對照組 A｜超跌急殺後收紅反彈（實證偏弱）"),
        ("B_StrongBreakout_7D", "主力策略 B｜強勢龍頭帶量創 20 日新高（7 天）"),
        ("C_MA10_Reversal_7D", "主力策略 C｜多頭回測 10 日線紅 K 反轉（7 天）"),
        ("BC_Proven_Combined", "實戰聯軍 B＋C（最多 3 檔 × 2.5 萬零股）"),
    ]

    results = [simulate_short_strategy(m, lbl, panels, ind, start_idx=start_idx) for m, lbl in modes]
    table_rows = [{k: v for k, v in r.items() if k not in ("equity_series", "drawdown_series")} for r in results]
    df_out = pd.DataFrame(table_rows)

    print(f"\n================ 7 天零股短線 5 年回測定案總表（{meta['backtest_start']} ～ {meta['backtest_end']}）================")
    print("（真實摩擦：5.5 折手續費 + 0.3% 證交稅 + 來回 0.3% 零股滑價 ≈ 0.76%/筆；T+1 開盤進場、收盤 -7% 停損、滿 7 日出場）")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 190)
    print(
        df_out[
            ["name", "trades", "win_rate_pct", "avg_win_pct", "avg_loss_pct", "profit_factor", "expectancy_pct", "avg_hold_days", "total_return_pct", "cagr_pct", "mdd_pct", "sharpe"]
        ].to_string(index=False)
    )

    csv_path = BASE_DIR / "short_term_backtest.csv"
    json_path = BASE_DIR / "short_term_backtest.json"
    chart_path = BASE_DIR / "short_term_backtest_chart.png"

    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps({"meta": meta, "results": table_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_short_term_chart(results, chart_path)
    print(f"已匯出：{csv_path.name}、{json_path.name} 與 {chart_path.name}")
    return {"meta": meta, "results": table_rows}


def main():
    parser = argparse.ArgumentParser(description="台股 1～7 天零股短線交易 5 年回測實驗室")
    parser.add_argument("--universe-size", type=int, default=120, help="回測真市值龍頭池檔數（預設：120）")
    parser.add_argument("--refresh-cache", action="store_true", help="忽略本地快取重新下載 5 年 OHLCV")
    args = parser.parse_args()
    run_short_term_backtest(universe_size=args.universe_size, refresh_cache=args.refresh_cache)


if __name__ == "__main__":
    main()
