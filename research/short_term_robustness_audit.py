"""夜間任務 2：短線策略（1～7 天零股波段）10 年期去過度擬合與真實 T+1 停損體檢（short_term_robustness_audit.py）。

修復舊版 short_term_backtest.py 的 4 大隱藏偏誤：
  1. 嚴格修復「收盤跌破 -7% 硬停損」的同日收盤成交前視偏誤 → 改為實盤真實的「T 日收盤觸發 → T+1 日開盤承受隔夜跳空與滑價出場」
  2. 單邊滑價拉高至盤中零股保守值 0.20%（來回 0.40%），跳空放棄門檻對齊實盤 +3.0%，Sharpe 扣除 1.5% 無風險利率
  3. [Part A] 使用 500 檔 10 年期（2017–2026）雙軌日 K ＋ 動態時點 Top 200 流動性入池（消滅 2026 市值存活者偏差），
     切分 In-Sample（2017–2023，含 2018/2020/2022 空頭）與 Pure OOS（2024–2026）檢驗 B / C 與 0050 Vol10 < 25% 高波防雷閘門
  4. [Part B] 使用本地 4 年完整 OHLCV ＋ FinMind 籌碼快取，實證檢驗實盤 B / C / T（投信剛啟動）/ D（投信多頭順勢）
     與當沖/借券雙防雷在 In-Sample（2022–2024）vs Pure OOS（2025–2026）的真實期望值與 Kronos 7 日樣本外穩定度

輸出：
  - short_term_robustness_report.json
  - short_term_10y_chart.png

使用方式：
  .\.venv\Scripts\python.exe -u short_term_robustness_audit.py
"""

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import datetime
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import robustness_audit as ra

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "backtest_cache"
OUT_JSON = BASE_DIR / "short_term_robustness_report.json"
OUT_CHART = BASE_DIR / "short_term_10y_chart.png"

INITIAL_CAPITAL = 100000.0
POSITION_BUDGET = 20000.0        # 對齊實盤 short_term_scanner.py（單筆 20,000 元，最多 5 檔）
MAX_CONCURRENT = 5
BUY_FEE = 0.001425               # 保守採用法定手續費（不預設打折），零股低消 1 元
SELL_FEE = 0.001425
MIN_FEE_TWD = 1.0
STOCK_TAX = 0.003
SLIPPAGE_ONE_WAY = 0.0020        # 盤中零股保守單邊滑價 0.20%
GAP_ABORT_PCT = 0.030            # 對齊實盤：隔日開盤跳空 > +3.0% 放棄不追
CLOSE_SL_PCT = -0.07             # 收盤跌破 -7% 觸發，於 T+1 開盤停損出場
HOLD_DAYS = 7                    # 持有滿 7 個交易日收盤結算（或隔日開盤結算）
MIN_AVG_VAL_20 = 150_000_000.0
RF_ANNUAL = 0.015


@dataclass
class STTrade:
    strat: str
    ticker: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    net_ret: float
    hold_days: int
    reason: str


def summarize_st(name: str, label: str, eq: pd.Series, trades: list[STTrade], split_date: str) -> dict:
    years = max(0.1, (eq.index[-1] - eq.index[0]).days / 365.25)
    tot_ret = (float(eq.iloc[-1]) / INITIAL_CAPITAL - 1.0) * 100.0
    cagr = ((float(eq.iloc[-1]) / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0
    mdd = float((eq / eq.cummax() - 1.0).min() * 100.0)
    dr = eq.pct_change().dropna()
    rf_d = RF_ANNUAL / 252.0
    sharpe = (float((dr - rf_d).mean()) * 252.0) / (float(dr.std()) * np.sqrt(252.0)) if (len(dr) > 2 and dr.std() > 0) else 0.0

    def _tstats(tlist: list[STTrade]) -> dict:
        if not tlist:
            return {"n": 0, "win_pct": 0.0, "pf": 0.0, "exp_pct": 0.0}
        rets = np.array([t.net_ret for t in tlist], dtype=float)
        wins = rets[rets > 0]
        losses = rets[rets <= 0]
        pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and abs(losses.sum()) > 1e-9 else (9.99 if len(wins) > 0 else 0.0)
        return {
            "n": len(tlist),
            "win_pct": round(float((rets > 0).mean() * 100.0), 1),
            "pf": round(pf, 2),
            "exp_pct": round(float(rets.mean() * 100.0), 2),
        }

    split_ts = pd.Timestamp(split_date)
    t_is = [t for t in trades if t.entry_date < split_ts]
    t_oos = [t for t in trades if t.entry_date >= split_ts]

    return {
        "name": name,
        "label_zh": label,
        "years": round(years, 2),
        "cagr_pct": round(cagr, 2),
        "total_return_pct": round(tot_ret, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe": round(sharpe, 2),
        "all_trades": _tstats(trades),
        "in_sample": _tstats(t_is),
        "out_of_sample": _tstats(t_oos),
        "equity_series": eq,
    }


def run_10y_pit_short_term(panels: dict[str, pd.DataFrame]) -> list[dict]:
    """Part A：10 年期（500 檔母體 → 動態時點 Top 200）短線真實 T+1 停損去過度擬合檢定"""
    c = panels["Close"]
    o = panels["Open"]
    rc = panels["RawClose"]
    ro = panels["RawOpen"]
    v = panels["Volume"]
    tv = panels["Turnover"]
    dates = c.index
    sat_cols = [tk for tk in c.columns if tk != "0050.TW"]

    ma10 = c.rolling(10).mean()
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60).mean()
    avg_val_20 = tv.rolling(20).mean()
    avg_val_60 = tv.rolling(60).mean()
    avg_vol_20 = v.rolling(20).mean()
    mom60 = c / c.shift(60) - 1.0
    bias60 = c / ma60 - 1.0
    ret1 = c.pct_change()
    high20_c_prev = c.rolling(20).max().shift(1)
    # 0050 10 日年化波動率（%）
    log_r0 = np.log(c["0050.TW"] / c["0050.TW"].shift(1))
    vol10_0 = log_r0.rolling(10).std() * np.sqrt(252.0) * 100.0

    start_idx = 80
    n_days = len(dates)

    modes = [
        ("B_Breakout_10Y", "策略 B｜帶量創20日收盤高（Vol10<25%）", {"B"}, True),
        ("C_MA10Rev_10Y", "策略 C｜強勢回測10日線轉紅（Vol10<25%）", {"C"}, True),
        ("BC_NoVolGate_10Y", "聯軍 B+C｜無波動閘門對照組", {"B", "C"}, False),
        ("BC_Vol10Gate_10Y", "聯軍 B+C｜含 0050 Vol10<25% 高波防雷", {"B", "C"}, True),
    ]

    results = []
    for m_name, m_label, allow_set, use_vol_gate in modes:
        cash = INITIAL_CAPITAL
        positions: dict[str, dict] = {}
        pending_entries: list[tuple[str, str]] = []
        pending_exits: dict[str, str] = {}
        trades: list[STTrade] = []
        eq_vals = np.full(n_days - start_idx, np.nan, dtype=float)

        for idx in range(start_idx, n_days):
            dt = dates[idx]
            o_row = o.iloc[idx]
            ro_row = ro.iloc[idx]
            c_row = c.iloc[idx]
            v_row = v.iloc[idx]

            # 1) 開盤優先執行「昨日收盤觸發之 -7% 硬停損 / 滿 7 日結算」（嚴格零前視，承受真實隔夜跳空與 0.20% 滑價）
            for tk, reason in list(pending_exits.items()):
                if tk not in positions:
                    pending_exits.pop(tk, None)
                    continue
                op_adj = o_row[tk]
                if not (np.isfinite(op_adj) and op_adj > 0 and v_row[tk] > 0):
                    continue
                pos = positions.pop(tk)
                pending_exits.pop(tk, None)
                sell_px = float(op_adj) * (1.0 - SLIPPAGE_ONE_WAY)
                gross = pos["units"] * sell_px
                fee = max(MIN_FEE_TWD, gross * SELL_FEE)
                tax = gross * STOCK_TAX
                net = max(0.0, gross - fee - tax)
                cash += net
                net_ret = (net / pos["cost_cash"]) - 1.0
                trades.append(STTrade(pos["strat"], tk, pos["entry_date"], dt, net_ret, idx - pos["entry_idx"], reason))

            # 2) 開盤執行昨日收盤產生的進場訊號（跳空 > +3.0% 放棄不追）
            for tk, stag in pending_entries:
                if len(positions) >= MAX_CONCURRENT or tk in positions:
                    continue
                op_adj = o_row[tk]
                op_raw = ro_row[tk]
                prev_c = c.iloc[idx - 1][tk]
                if not (np.isfinite(op_adj) and op_adj > 0 and np.isfinite(prev_c) and prev_c > 0 and v_row[tk] > 0):
                    continue
                if (float(op_adj) / float(prev_c) - 1.0) > GAP_ABORT_PCT:
                    continue
                budget = min(POSITION_BUDGET, cash * 0.98)
                if budget < 5000.0:
                    continue
                buy_adj = float(op_adj) * (1.0 + SLIPPAGE_ONE_WAY)
                if np.isfinite(op_raw) and op_raw > 0:
                    buy_raw = float(op_raw) * (1.0 + SLIPPAGE_ONE_WAY)
                    est_fee = max(MIN_FEE_TWD, budget * BUY_FEE)
                    n_sh = int(max(0.0, budget - est_fee) // buy_raw)
                    if n_sh <= 0:
                        continue
                    gross_spend = n_sh * buy_raw
                    fee = max(MIN_FEE_TWD, gross_spend * BUY_FEE)
                    if gross_spend + fee > cash:
                        continue
                    units = gross_spend / buy_adj
                    total_spend = gross_spend + fee
                else:
                    fee = max(MIN_FEE_TWD, budget * BUY_FEE)
                    units = (budget - fee) / buy_adj
                    total_spend = budget
                cash -= total_spend
                positions[tk] = {
                    "strat": stag,
                    "entry_idx": idx,
                    "entry_date": dt,
                    "entry_adj": buy_adj,
                    "units": units,
                    "cost_cash": total_spend,
                }
            pending_entries = []

            # 3) 收盤估值與出場訊號判定（觸發後排入 T+1 開盤出場）
            pos_val = 0.0
            for tk, pos in positions.items():
                px = c_row[tk]
                if np.isfinite(px) and px > 0:
                    pos_val += pos["units"] * float(px)
                    hold_d = idx - pos["entry_idx"] + 1
                    curr_r = float(px) / pos["entry_adj"] - 1.0
                    if curr_r <= CLOSE_SL_PCT:
                        pending_exits[tk] = "T+1開盤(-7%硬停損)"
                    elif hold_d >= HOLD_DAYS:
                        pending_exits[tk] = f"滿{HOLD_DAYS}日隔日結算"
            eq_vals[idx - start_idx] = cash + pos_val

            # 4) T 日收盤產生明日進場候選（動態時點 Top 200 流動性池）
            free_slots = MAX_CONCURRENT - (len(positions) - len(pending_exits))
            if free_slots <= 0 or idx >= n_days - 1:
                continue
            p0 = c_row["0050.TW"]
            m60_0 = ma60.iloc[idx]["0050.TW"]
            v10_0 = vol10_0.iloc[idx]
            if not (np.isfinite(p0) and np.isfinite(m60_0) and p0 >= m60_0):
                continue
            if use_vol_gate and np.isfinite(v10_0) and float(v10_0) >= 25.0:
                continue

            v60_row = avg_val_60.iloc[idx][sat_cols].dropna()
            pit_top200 = set(v60_row.nlargest(200).index)

            cands: list[tuple[str, str, float]] = []
            rc_row = rc.iloc[idx]
            v20_row = avg_val_20.iloc[idx]
            av20_row = avg_vol_20.iloc[idx]
            m20_row = ma20.iloc[idx]
            m60_row = ma60.iloc[idx]
            mom_row = mom60.iloc[idx]
            b60_row = bias60.iloc[idx]
            r1_row = ret1.iloc[idx]
            h20_row = high20_c_prev.iloc[idx]
            m10_prev = ma10.iloc[idx - 1]
            c_prev_row = c.iloc[idx - 1]
            o_prev_row = o.iloc[idx - 1]

            for tk in pit_top200:
                if tk in positions:
                    continue
                px = c_row[tk]
                op = o_row[tk]
                rpx = rc_row[tk]
                if not (np.isfinite(px) and np.isfinite(op) and np.isfinite(rpx) and 20.0 <= rpx <= 1500.0):
                    continue
                if not (np.isfinite(v20_row[tk]) and v20_row[tk] >= MIN_AVG_VAL_20):
                    continue
                m20_v, m60_v, mom_v, b60_v, r1_v = m20_row[tk], m60_row[tk], mom_row[tk], b60_row[tk], r1_row[tk]
                if not (np.isfinite(m20_v) and np.isfinite(m60_v) and np.isfinite(mom_v) and np.isfinite(b60_v) and np.isfinite(r1_v)):
                    continue
                if not (px > m20_v > m60_v and mom_v > 0.20):
                    continue

                if "B" in allow_set:
                    h20_v = h20_row[tk]
                    av20_v = av20_row[tk]
                    if (
                        np.isfinite(h20_v) and px > h20_v
                        and np.isfinite(av20_v) and av20_v > 0 and v_row[tk] >= 1.8 * av20_v
                        and 0.02 <= r1_v <= 0.085 and b60_v <= 0.25
                    ):
                        cands.append((tk, "B", float(mom_v)))
                        continue
                if "C" in allow_set:
                    prev_bar_min = min(c_prev_row[tk], o_prev_row[tk]) if np.isfinite(o_prev_row[tk]) else c_prev_row[tk]
                    if (
                        np.isfinite(prev_bar_min) and np.isfinite(m10_prev[tk]) and prev_bar_min <= m10_prev[tk]
                        and px > op and 0.015 <= r1_v <= 0.07 and b60_v <= 0.22
                    ):
                        cands.append((tk, "C", float(mom_v)))

            cands.sort(key=lambda x: (2 if x[1] == "B" else 1, x[2]), reverse=True)
            for tk, stag, _ in cands[:free_slots]:
                pending_entries.append((tk, stag))

        eq_s = pd.Series(eq_vals, index=dates[start_idx:], name=m_name)
        results.append(summarize_st(m_name, m_label, eq_s, trades, split_date="2024-01-01"))
    return results


def run_4y_bctd_chip_audit() -> dict:
    """Part B：4 年實盤 B / C / T / D 四大訊號獨立期望值（嚴格 T+1 開盤進出場 + 0.20% 滑價）與 Kronos 樣本外拆解"""
    panels_5y, _ = ra.load_or_build_clean_panels(universe_size=120, period="5y", refresh=False)
    with open(CACHE_DIR / "finmind_chips_4y_n120.pkl", "rb") as f:
        chips = pickle.load(f)

    c = panels_5y["Close"]
    o = panels_5y["Open"]
    v = panels_5y["Volume"]
    tv = panels_5y["Turnover"]
    dates = c.index
    sat_cols = [tk for tk in c.columns if tk != "0050.TW"]

    it_ratio_5d = chips["it_ratio_5d"].reindex(index=dates, columns=sat_cols)
    it_days_5d = chips["it_buy_days_5d"].reindex(index=dates, columns=sat_cols)
    fi_ratio_5d = chips["fi_ratio_5d"].reindex(index=dates, columns=sat_cols)
    dt_1d = chips["dt_ratio_1d"].reindex(index=dates, columns=sat_cols)
    lf_5d = chips["lend_fee_5d"].reindex(index=dates, columns=sat_cols)

    ma5 = c.rolling(5).mean()
    ma10 = c.rolling(10).mean()
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60).mean()
    avg_val_20 = tv.rolling(20).mean()
    avg_vol_20 = v.rolling(20).mean()
    mom20 = c / c.shift(20) - 1.0
    mom60 = c / c.shift(60) - 1.0
    bias60 = c / ma60 - 1.0
    ret1 = c.pct_change()
    h20_prev = c.rolling(20).max().shift(1)
    log_r0 = np.log(c["0050.TW"] / c["0050.TW"].shift(1))
    vol10_0 = log_r0.rolling(10).std() * np.sqrt(252.0) * 100.0

    start_idx = max(80, int(dates.searchsorted(pd.Timestamp("2022-10-03"))))
    n_days = len(dates)
    per_signal: dict[str, list[tuple[pd.Timestamp, float]]] = {"B": [], "C": [], "T": [], "D": []}

    for idx in range(start_idx, n_days - HOLD_DAYS - 2):
        dt = dates[idx]
        p0, m60_0, v10_0 = c.iloc[idx]["0050.TW"], ma60.iloc[idx]["0050.TW"], vol10_0.iloc[idx]
        if not (np.isfinite(p0) and np.isfinite(m60_0) and p0 >= m60_0):
            continue
        if np.isfinite(v10_0) and float(v10_0) >= 25.0:
            continue

        for tk in sat_cols:
            px, op = c.iloc[idx][tk], o.iloc[idx][tk]
            if not (np.isfinite(px) and np.isfinite(op) and np.isfinite(avg_val_20.iloc[idx][tk]) and avg_val_20.iloc[idx][tk] >= MIN_AVG_VAL_20):
                continue
            # 套用實盤雙防雷：當沖 < 45%、借券費率 < 3%
            dtv, lfv = dt_1d.iloc[idx][tk], lf_5d.iloc[idx][tk]
            if (pd.notna(dtv) and float(dtv) >= 45.0) or (pd.notna(lfv) and float(lfv) >= 3.0):
                continue
            m5v, m20v, m60v = ma5.iloc[idx][tk], ma20.iloc[idx][tk], ma60.iloc[idx][tk]
            mom20v, mom60v, b60v, r1v = mom20.iloc[idx][tk], mom60.iloc[idx][tk], bias60.iloc[idx][tk], ret1.iloc[idx][tk]
            if not (np.isfinite(m5v) and np.isfinite(m20v) and np.isfinite(m60v) and np.isfinite(mom60v) and np.isfinite(b60v) and np.isfinite(r1v)):
                continue

            itr = it_ratio_5d.iloc[idx][tk]
            itd = it_days_5d.iloc[idx][tk]
            fir = fi_ratio_5d.iloc[idx][tk]
            # 排除外資大幅倒貨土洋對作
            if pd.notna(fir) and float(fir) < -5.0:
                continue

            matched = None
            if px > m20v > m60v and mom60v > 0.20 and np.isfinite(h20_prev.iloc[idx][tk]) and px > h20_prev.iloc[idx][tk] and avg_vol_20.iloc[idx][tk] > 0 and v.iloc[idx][tk] >= 1.8 * avg_vol_20.iloc[idx][tk] and 0.02 <= r1v <= 0.085 and b60v <= 0.25:
                matched = "B"
            elif px > m20v > m60v and mom60v > 0.20 and np.isfinite(ma10.iloc[idx - 1][tk]) and min(c.iloc[idx - 1][tk], o.iloc[idx - 1][tk]) <= ma10.iloc[idx - 1][tk] and px > op and 0.015 <= r1v <= 0.07 and b60v <= 0.22:
                matched = "C"
            elif px > m5v > m20v > m60v and pd.notna(itd) and float(itd) >= 2 and pd.notna(itr) and float(itr) >= 2.0 and 0.0 <= r1v <= 0.065 and b60v <= 0.20:
                matched = "T"
            elif px > m20v > m60v and pd.notna(itr) and float(itr) > 0.0 and np.isfinite(mom20v) and mom20v > 0.02 and -0.025 <= r1v <= 0.065 and b60v <= 0.25:
                matched = "D"

            if not matched:
                continue

            # 嚴格 T+1 開盤進場（跳空 > +3% 放棄），若收盤 <= -7% 則於次日開盤停損，否則第 7 日次日開盤結算
            ent_o = o.iloc[idx + 1][tk]
            if not (np.isfinite(ent_o) and ent_o > 0 and v.iloc[idx + 1][tk] > 0):
                continue
            if (float(ent_o) / float(px) - 1.0) > GAP_ABORT_PCT:
                continue
            buy_p = float(ent_o) * (1.0 + SLIPPAGE_ONE_WAY)
            exit_p = np.nan
            for k in range(1, HOLD_DAYS + 1):
                cl_k = c.iloc[idx + k][tk]
                if np.isfinite(cl_k) and (float(cl_k) / buy_p - 1.0) <= CLOSE_SL_PCT:
                    ex_o = o.iloc[idx + k + 1][tk]
                    exit_p = float(ex_o) * (1.0 - SLIPPAGE_ONE_WAY) if (np.isfinite(ex_o) and ex_o > 0) else float(cl_k) * (1.0 - SLIPPAGE_ONE_WAY)
                    break
            if not np.isfinite(exit_p):
                ex_o = o.iloc[idx + HOLD_DAYS + 1][tk]
                cl_last = c.iloc[idx + HOLD_DAYS][tk]
                exit_p = float(ex_o) * (1.0 - SLIPPAGE_ONE_WAY) if (np.isfinite(ex_o) and ex_o > 0) else float(cl_last) * (1.0 - SLIPPAGE_ONE_WAY)
            net_r = ((exit_p * (1.0 - SELL_FEE - STOCK_TAX)) / (buy_p * (1.0 + BUY_FEE))) - 1.0
            per_signal[matched].append((dt, float(net_r)))

    sig_summary = {}
    split_ts = pd.Timestamp("2025-01-01")
    for k, rows in per_signal.items():
        def _calc(sub):
            if not sub:
                return {"n": 0, "win_pct": 0.0, "pf": 0.0, "exp_pct": 0.0}
            arr = np.array([x[1] for x in sub], dtype=float)
            w = arr[arr > 0]
            l = arr[arr <= 0]
            pf = float(w.sum() / abs(l.sum())) if len(l) > 0 and abs(l.sum()) > 1e-9 else 0.0
            return {"n": len(sub), "win_pct": round(float((arr > 0).mean() * 100.0), 1), "pf": round(pf, 2), "exp_pct": round(float(arr.mean() * 100.0), 2)}
        sig_summary[k] = {
            "all_4y": _calc(rows),
            "in_sample_2022_2024": _calc([x for x in rows if x[0] < split_ts]),
            "out_of_sample_2025_2026": _calc([x for x in rows if x[0] >= split_ts]),
        }

    # 順便對既有 kronos_eval_mini_signals.csv 做嚴格樣本外（>= 2025-09，Kronos 論文發佈後）拆解
    kronos_oot = {}
    k_csv = BASE_DIR / "kronos_eval_mini_signals.csv"
    if k_csv.exists():
        kdf = pd.read_csv(k_csv)
        dt_col = "entry_date" if "entry_date" in kdf.columns else ("signal_date" if "signal_date" in kdf.columns else kdf.columns[0])
        ret_col = "net_ret_pct" if "net_ret_pct" in kdf.columns else ("net_ret" if "net_ret" in kdf.columns else None)
        pred_col = "kronos_pred_7d" if "kronos_pred_7d" in kdf.columns else ("pred_ret_7d" if "pred_ret_7d" in kdf.columns else None)
        if ret_col and pred_col:
            kdf["_dt"] = pd.to_datetime(kdf[dt_col], errors="coerce")
            for tag, mask in [("pre_202509", kdf["_dt"] < "2025-09-01"), ("pure_oot_202509_plus", kdf["_dt"] >= "2025-09-01")]:
                sub = kdf[mask].dropna(subset=[ret_col, pred_col])
                pos = sub[sub[pred_col] > 0][ret_col]
                neg = sub[sub[pred_col] <= 0][ret_col]
                kronos_oot[tag] = {
                    "n": int(len(sub)),
                    "gt0_n": int(len(pos)),
                    "gt0_avg_pct": round(float(pos.mean()), 2) if len(pos) else 0.0,
                    "gt0_win_pct": round(float((pos > 0).mean() * 100.0), 1) if len(pos) else 0.0,
                    "le0_n": int(len(neg)),
                    "le0_avg_pct": round(float(neg.mean()), 2) if len(neg) else 0.0,
                }

    return {"signal_bctd_4y_t1_sl": sig_summary, "kronos_7d_oot_check": kronos_oot}


def plot_st_chart(res_10y: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 7.2), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    fig.patch.set_facecolor("#ffffff")
    colors = ["#0ea5e9", "#10b981", "#f59e0b", "#1d4ed8"]
    for i, r in enumerate(res_10y):
        eq = r["equity_series"]
        dd = (eq / eq.cummax() - 1.0) * 100.0
        col = colors[i % len(colors)]
        lw = 2.5 if "Vol10Gate" in r["name"] else 1.8
        lbl = f"{r['name']} (CAGR {r['cagr_pct']:+.1f}%, MDD {r['mdd_pct']:.1f}%, Sh {r['sharpe']:.2f}, OOS PF {r['out_of_sample']['pf']:.2f})"
        ax1.plot(eq.index, eq.values, label=lbl, color=col, linewidth=lw)
        ax2.plot(dd.index, dd.values, label=r["name"], color=col, linewidth=max(1.2, lw - 0.5))
    ax1.set_facecolor("#f8fafc")
    ax1.axhline(INITIAL_CAPITAL, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax1.set_title("10-Year Short-Term De-Overfit Audit (500-Stock PIT Top 200, T+1 Open Stop-Loss, 0.20% Slip)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Portfolio Value (TWD)")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.3)
    ax2.set_facecolor("#f8fafc")
    ax2.set_ylabel("Drawdown (%)")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"已輸出短線 10 年期去過度擬合圖表：{out_path}")


def main():
    panels_10y, meta_10y = ra.load_or_build_clean_panels(universe_size=500, period="10y", refresh=False)
    print(f"\n================ 夜間任務 2：短線策略 10 年期去過度擬合體檢（母體 {meta_10y['universe_loaded']} 檔 → 動態 Top 200）================")
    res_10y = run_10y_pit_short_term(panels_10y)
    for r in res_10y:
        print(
            f"  {r['name']:<18} | 10Y CAGR {r['cagr_pct']:+5.2f}% | MDD {r['mdd_pct']:6.2f}% | Sh {r['sharpe']:+.2f} "
            f"| IS(17-23): n={r['in_sample']['n']:3d}, PF {r['in_sample']['pf']:.2f}, Exp {r['in_sample']['exp_pct']:+.2f}% "
            f"| OOS(24-26): n={r['out_of_sample']['n']:3d}, PF {r['out_of_sample']['pf']:.2f}, Exp {r['out_of_sample']['exp_pct']:+.2f}%"
        )

    plot_st_chart(res_10y, OUT_CHART)

    print("\n--- Part B：4 年實盤 B / C / T / D 獨立訊號檢定（T+1 開盤停損 + 0.20% 滑價 + 雙防雷）---")
    part_b = run_4y_bctd_chip_audit()
    for sig, d in part_b["signal_bctd_4y_t1_sl"].items():
        print(
            f"  訊號 {sig} | 全期: n={d['all_4y']['n']:3d}, 勝率 {d['all_4y']['win_pct']:4.1f}%, PF {d['all_4y']['pf']:.2f}, Exp {d['all_4y']['exp_pct']:+.2f}% "
            f"| IS(22-24): PF {d['in_sample_2022_2024']['pf']:.2f} ({d['in_sample_2022_2024']['exp_pct']:+.2f}%) "
            f"| OOS(25-26): PF {d['out_of_sample_2025_2026']['pf']:.2f} ({d['out_of_sample_2025_2026']['exp_pct']:+.2f}%)"
        )
    if part_b["kronos_7d_oot_check"]:
        print("\n--- Kronos 7 日短線 AI 樣本外拆解（2025-09 論文發佈前後）---")
        for tag, kd in part_b["kronos_7d_oot_check"].items():
            print(f"  {tag:<22} | n={kd['n']:4d} | >0% 組: n={kd['gt0_n']:3d}, 勝率 {kd['gt0_win_pct']:4.1f}%, 均報酬 {kd['gt0_avg_pct']:+.2f}% | <=0% 組均報酬 {kd['le0_avg_pct']:+.2f}%")

    clean_10y = [{k: v for k, v in r.items() if k != "equity_series"} for r in res_10y]
    payload = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "part_a_10y_pit_short_term": clean_10y,
        "part_b_4y_bctd_and_kronos": part_b,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n夜間任務 2 完成：{OUT_JSON.name} 與 {OUT_CHART.name}")


if __name__ == "__main__":
    main()
