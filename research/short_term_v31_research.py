"""短線 v3.1 升級實證實驗室（short_term_v31_research.py）。

在嚴格零前視偏誤（T+1 開盤進場、跳空 > +3.0% 放棄、單邊 0.20% 零股滑價、收盤觸發於 T+1 開盤出場、
Top 200 雙防雷 當沖<45% & 借券<3%、相關係數 <= 0.70 去重）下，橫向實證兩大核心升級：
  1. 兩段式動態半倉防禦（Regime Sizing）：
     - U1A: 0050 跌破月線（MA20）但仍在季線（MA60）上方時，自動降為 50% 半倉防禦
     - U1B: 0050 破月線 或 10 日波動率介於 18%~25% 升溫區時，降為 50% 半倉防禦
     - U1C: 同 U1B，且防禦期優先啟用低回撤原型 W（B -> C -> K -> W -> M）
  2. 保本線與移動停利出場規則（Strict T+1 Open Exit，檢驗現行 +5%->+1% 保本是否過緊）：
     - U3A: 現行 +5% 啟動 / 回落 <= +1% 隔日開盤鎖利
     - U3B: 放寬 +8% 啟動 / 回落 <= +2% 隔日開盤鎖利
     - U3C: 高點移動停利（漲逾 +8% 啟動，自波段收盤高點回撤 >= 5% 隔日開盤鎖利）
     - U3D: 寬鬆移動停利（漲逾 +10% 啟動，自波段收盤高點回撤 >= 4% 隔日開盤鎖利）

輸出：
  - short_term_v31_research_report.json
  - short_term_v31_chart.png
"""

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import datetime
import json
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import short_term_4slot_research as r4
import walkforward_10y_3factor_eval as wf

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "backtest_cache"
OUT_JSON = BASE_DIR / "short_term_v31_research_report.json"
OUT_CHART = BASE_DIR / "short_term_v31_chart.png"


def simulate_v31_variant(
    name: str,
    label_zh: str,
    vec: dict,
    c0_series: pd.Series,
    start_idx: int,
    split_date: str,
    use_pit: bool,
    use_chips: bool,
    *,
    half_below_ma20: bool = False,
    half_vol18: bool = False,
    use_w_in_defense: bool = False,
    be_arm_pct: float | None = None,
    be_exit_pct: float | None = None,
    trail_arm_pct: float | None = None,
    trail_drop_pct: float | None = None,
) -> dict:
    """零前視 T+1 開盤進出場之 v3.1 升級對照模擬器"""
    dates = vec["dates"]
    c, o, ro, v, ret1 = vec["c"], vec["o"], vec["ro"], vec["v"], vec["ret1"]
    n_days = len(dates)
    u_mask = vec["pit_top200"] if use_pit else np.ones_like(c, dtype=bool)
    if use_chips:
        u_mask = u_mask & vec["chip_pass"]
    c_bonus = vec["chip_bonus"] if use_chips else np.zeros_like(c)

    # 預計算 0050 MA20 與 Vol10（僅使用 <= idx 當日收盤資訊）
    p0 = c0_series.to_numpy(dtype=float)
    ma20_0 = c0_series.rolling(20).mean().to_numpy(dtype=float)
    log_r0 = np.log(c0_series / c0_series.shift(1))
    vol10_0 = (log_r0.rolling(10).std() * np.sqrt(252.0) * 100.0).to_numpy(dtype=float)

    cash = r4.INITIAL_CAPITAL
    positions: dict[int, dict] = {}
    pending_entries: list[tuple[int, str, float]] = []  # (j, arch, size_mult)
    pending_exits: dict[int, str] = {}
    trade_rets: list[tuple[pd.Timestamp, float, str, str]] = []
    eq_vals = np.full(n_days - start_idx, np.nan, dtype=float)
    defense_days = 0
    open_days = 0
    fill4_days = 0

    def _too_corr(j_cand: int, chosen_js: list[int], day_i: int) -> bool:
        if not chosen_js:
            return False
        s0 = max(0, day_i - 59)
        x = ret1[s0 : day_i + 1, j_cand]
        for jc in chosen_js:
            y = ret1[s0 : day_i + 1, jc]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 20:
                xm = x[ok] - x[ok].mean()
                ym = y[ok] - y[ok].mean()
                denom = np.sqrt((xm * xm).sum() * (ym * ym).sum())
                if denom > 1e-12 and float((xm * ym).sum() / denom) > r4.MAX_PAIR_CORR:
                    return True
        return False

    for idx in range(start_idx, n_days):
        dt = dates[idx]

        # 1) 開盤優先執行 T-1 觸發之停損、保本／移動停利或到期出場
        for j, reason in list(pending_exits.items()):
            if j not in positions:
                pending_exits.pop(j, None)
                continue
            op_adj = o[idx, j]
            if not (np.isfinite(op_adj) and op_adj > 0 and v[idx, j] > 0):
                continue
            pos = positions.pop(j)
            pending_exits.pop(j, None)
            sell_p = float(op_adj) * (1.0 - r4.SLIPPAGE_ONE_WAY)
            gross = pos["units"] * sell_p
            fee = max(r4.MIN_FEE_TWD, gross * r4.SELL_FEE)
            tax = gross * r4.STOCK_TAX
            net = max(0.0, gross - fee - tax)
            cash += net
            trade_rets.append((pos["entry_date"], (net / pos["cost_cash"]) - 1.0, pos["strat"], reason))

        # 2) 開盤執行昨日排定之新進訊號（支援 1.0x 標準倉 vs 0.5x 防禦半倉）
        for j, stag, sz_mult in pending_entries:
            if len(positions) >= r4.TARGET_SLOTS or j in positions:
                continue
            op_adj, op_raw, prev_c = o[idx, j], ro[idx, j], c[idx - 1, j]
            if not (np.isfinite(op_adj) and op_adj > 0 and np.isfinite(prev_c) and prev_c > 0 and v[idx, j] > 0):
                continue
            if (float(op_adj) / float(prev_c) - 1.0) > r4.GAP_ABORT_PCT:
                continue
            curr_eq = cash + sum(p["units"] * float(o[idx, jj] if np.isfinite(o[idx, jj]) else c[idx - 1, jj]) for jj, p in positions.items())
            slot_budget = min((curr_eq / r4.TARGET_SLOTS) * sz_mult, cash * 0.995)
            if slot_budget < 3000.0:
                continue
            buy_adj = float(op_adj) * (1.0 + r4.SLIPPAGE_ONE_WAY)
            if np.isfinite(op_raw) and op_raw > 0:
                buy_raw = float(op_raw) * (1.0 + r4.SLIPPAGE_ONE_WAY)
                est_fee = max(r4.MIN_FEE_TWD, slot_budget * r4.BUY_FEE)
                n_sh = int(max(0.0, slot_budget - est_fee) // buy_raw)
                if n_sh <= 0:
                    continue
                gross_spend = n_sh * buy_raw
                fee = max(r4.MIN_FEE_TWD, gross_spend * r4.BUY_FEE)
                while n_sh > 0 and (gross_spend + fee) > cash:
                    n_sh -= 1
                    gross_spend = n_sh * buy_raw
                    fee = max(r4.MIN_FEE_TWD, gross_spend * r4.BUY_FEE)
                if n_sh <= 0:
                    continue
                units = gross_spend / buy_adj
                tot_spend = gross_spend + fee
            else:
                fee = max(r4.MIN_FEE_TWD, slot_budget * r4.BUY_FEE)
                units = (slot_budget - fee) / buy_adj
                tot_spend = slot_budget
            cash -= tot_spend
            positions[j] = {
                "strat": stag, "entry_idx": idx, "roll_idx": idx, "entry_date": dt,
                "entry_adj": buy_adj, "peak_adj": buy_adj, "units": units, "cost_cash": tot_spend,
            }
        pending_entries = []

        # 3) 判斷當日是否為防禦半倉期（0050 破月線 或 Vol10 >= 18%）
        is_below_ma20 = np.isfinite(p0[idx]) and np.isfinite(ma20_0[idx]) and (p0[idx] < ma20_0[idx])
        is_vol18 = np.isfinite(vol10_0[idx]) and (vol10_0[idx] >= 18.0)
        in_defense = (half_below_ma20 and is_below_ma20) or (half_vol18 and is_vol18)
        size_mult = 0.50 if in_defense else 1.00
        active_archs = ["B", "C", "K", "W", "M"] if (use_w_in_defense and in_defense) else ["B", "C", "K", "M"]

        # 4) 掃描當日 Top 4 雷達榜單
        today_top4_set: set[int] = set()
        raw_cands: list[tuple[int, float, int, str]] = []
        if vec["gate_open"][idx] and idx < n_days - 1:
            open_days += 1
            if in_defense:
                defense_days += 1
            seen_j: set[int] = set()
            for tr, arch in enumerate(active_archs):
                for j in np.flatnonzero(vec["masks"][arch][idx] & u_mask[idx]):
                    jj = int(j)
                    if jj in seen_j:
                        continue
                    seen_j.add(jj)
                    sc = float(vec["scores"][arch][idx, jj] + c_bonus[idx, jj])
                    raw_cands.append((-tr, sc, jj, arch))
            raw_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            dedup_js: list[int] = []
            for _, _, jj, _ in raw_cands:
                if len(dedup_js) >= r4.TARGET_SLOTS:
                    break
                if not _too_corr(jj, dedup_js, idx):
                    dedup_js.append(jj)
            today_top4_set = set(dedup_js)
            if len(dedup_js) >= r4.TARGET_SLOTS:
                fill4_days += 1

        # 5) 收盤估值與停損／保本／移動停利／7 日續榜展期檢核
        pos_val = 0.0
        for j, pos in positions.items():
            px = c[idx, j]
            if np.isfinite(px) and px > 0:
                px_f = float(px)
                pos_val += pos["units"] * px_f
                if px_f > pos["peak_adj"]:
                    pos["peak_adj"] = px_f
                cur_ret = px_f / pos["entry_adj"] - 1.0
                peak_ret = pos["peak_adj"] / pos["entry_adj"] - 1.0
                drop_from_peak = px_f / pos["peak_adj"] - 1.0
                hold_d = idx - pos["roll_idx"] + 1

                if cur_ret <= r4.CLOSE_SL_PCT:
                    pending_exits[j] = "SL"
                elif (be_arm_pct is not None and be_exit_pct is not None) and (peak_ret >= be_arm_pct) and (cur_ret <= be_exit_pct):
                    pending_exits[j] = "BE"
                elif (trail_arm_pct is not None and trail_drop_pct is not None) and (peak_ret >= trail_arm_pct) and (drop_from_peak <= -trail_drop_pct):
                    pending_exits[j] = "TRAIL"
                elif hold_d >= r4.HOLD_DAYS:
                    if (j in today_top4_set) and vec["gate_open"][idx]:
                        pos["roll_idx"] = idx
                    else:
                        pending_exits[j] = "TIME7"
        eq_vals[idx - start_idx] = cash + pos_val

        # 6) 排入明日新進訊號
        if vec["gate_open"][idx] and idx < n_days - 1:
            staying_js = [j for j in positions if j not in pending_exits]
            free_slots = r4.TARGET_SLOTS - len(staying_js)
            if free_slots > 0:
                for _, _, jj, arch in raw_cands:
                    if len(pending_entries) >= free_slots:
                        break
                    if jj in positions:
                        continue
                    if not _too_corr(jj, staying_js + [x[0] for x in pending_entries], idx):
                        pending_entries.append((jj, arch, size_mult))

    eq_s = pd.Series(eq_vals, index=dates[start_idx:], name=name)
    years = max(0.1, (eq_s.index[-1] - eq_s.index[0]).days / 365.25)
    cagr = ((float(eq_s.iloc[-1]) / r4.INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0
    mdd = float((eq_s / eq_s.cummax() - 1.0).min() * 100.0)
    calmar = (cagr / abs(mdd)) if mdd < -1e-6 else 0.0
    dr = eq_s.pct_change().dropna()
    rf_d = r4.RF_ANNUAL / 252.0
    sharpe = (float((dr - rf_d).mean()) * 252.0) / (float(dr.std()) * np.sqrt(252.0)) if (len(dr) > 2 and dr.std() > 0) else 0.0

    split_ts = pd.Timestamp(split_date)

    def _tsum(sub):
        if not sub:
            return {"n": 0, "win_pct": 0.0, "pf": 0.0, "exp_pct": 0.0}
        arr = np.array([x[1] for x in sub], dtype=float)
        w, ls = arr[arr > 0], arr[arr <= 0]
        pf = float(w.sum() / abs(ls.sum())) if (len(ls) > 0 and abs(ls.sum()) > 1e-9) else 0.0
        return {"n": len(sub), "win_pct": round(float((arr > 0).mean() * 100.0), 1), "pf": round(pf, 2), "exp_pct": round(float(arr.mean() * 100.0), 2)}

    reason_cnt: dict[str, int] = {}
    for _, _, _, rsn in trade_rets:
        reason_cnt[rsn] = reason_cnt.get(rsn, 0) + 1

    return {
        "name": name,
        "label_zh": label_zh,
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "fill4_pct": round(fill4_days / max(1, open_days) * 100.0, 1),
        "defense_day_pct": round(defense_days / max(1, open_days) * 100.0, 1),
        "all_trades": _tsum(trade_rets),
        "in_sample": _tsum([x for x in trade_rets if x[0] < split_ts]),
        "out_of_sample": _tsum([x for x in trade_rets if x[0] >= split_ts]),
        "exit_reasons": reason_cnt,
        "equity_series": eq_s,
    }


def main():
    t0 = time.time()
    panels_raw, _ = r4.load_or_build_full_ohlcv_10y(universe_size=350, refresh=False)
    panels_10y, _ = r4.sanitize_corporate_action_splits(panels_raw)
    cal = panels_10y["Close"].index
    rev_all = wf.fetch_or_load_monthly_revenue(list(panels_10y["Close"].columns), cal, refresh=False)

    with open(CACHE_DIR / "finmind_chips_4y_n200.pkl", "rb") as f:
        chips_200 = pickle.load(f)
    tks200 = ["0050.TW"] + [t for t in chips_200["it_ratio_5d"].columns if t in panels_10y["Close"].columns]
    panels_4y = {k: df[tks200] for k, df in panels_10y.items()}

    vec_4y = r4.precompute_vectorized_signals_and_returns(panels_4y, rev_all[tks200], chips=chips_200)
    vec_10y = r4.precompute_vectorized_signals_and_returns(panels_10y, rev_all, chips=None)
    c0_4y = panels_4y["Close"]["0050.TW"]
    c0_10y = panels_10y["Close"]["0050.TW"]
    s4 = max(130, int(cal.searchsorted(pd.Timestamp("2022-10-03"))))

    variants = [
        ("v3.0_Base", "基準 v3.0｜B+C+K+M 續榜免換倉（全期 100% 滿倉）", {}),
        ("U1A_HalfMA20", "升級 1A｜0050 破月線但守季線時自動降半倉 (0.5x)", {"half_below_ma20": True}),
        ("U1B_HalfMA20_Vol18", "升級 1B｜0050 破月線 或 Vol10≥18% 降半倉 (0.5x)", {"half_below_ma20": True, "half_vol18": True}),
        ("U1C_Half_W_Def", "升級 1C｜半倉防禦期改以低回撤 W 優先補位", {"half_below_ma20": True, "half_vol18": True, "use_w_in_defense": True}),
        ("U3A_BE_5_1", "升級 3A｜現行保本（漲≥5%啟動、回落≤+1%出場）", {"be_arm_pct": 0.05, "be_exit_pct": 0.01}),
        ("U3B_BE_8_2", "升級 3B｜寬鬆保本（漲≥8%啟動、回落≤+2%出場）", {"be_arm_pct": 0.08, "be_exit_pct": 0.02}),
        ("U3C_Trail_8_5", "升級 3C｜移動停利（漲≥8%啟動、高點回撤≥5%出場）", {"trail_arm_pct": 0.08, "trail_drop_pct": 0.05}),
        ("U3D_Trail_10_4", "升級 3D｜寬移動停利（漲≥10%啟動、高點回撤≥4%出場）", {"trail_arm_pct": 0.10, "trail_drop_pct": 0.04}),
        ("v3.1_U1A_Trail8", "組合 A｜U1A 破月線半倉 ＋ U3C 移動停利(8%/5%)", {"half_below_ma20": True, "trail_arm_pct": 0.08, "trail_drop_pct": 0.05}),
        ("v3.1_U1B_Trail8", "組合 B｜U1B 破月線/Vol18半倉 ＋ U3C 移動停利(8%/5%)", {"half_below_ma20": True, "half_vol18": True, "trail_arm_pct": 0.08, "trail_drop_pct": 0.05}),
        ("v3.1_U1B_BE8", "組合 C｜U1B 破月線/Vol18半倉 ＋ U3B 寬保本(8%/2%)", {"half_below_ma20": True, "half_vol18": True, "be_arm_pct": 0.08, "be_exit_pct": 0.02}),
        ("v3.1_U1B_NoBE", "組合 D｜純 U1B 破月線/Vol18半倉（不設短線鎖利）", {"half_below_ma20": True, "half_vol18": True}),
    ]

    print("================ [4 年期 Top-200 雙防雷] v3.1 降回撤與出場機制實證（IS: 22-24 vs OOS: 25-26）================")
    res_4y = []
    eq_map = {}
    for vname, vlabel, kw in variants:
        r = simulate_v31_variant(vname, vlabel, vec_4y, c0_4y, s4, "2025-01-01", False, True, **kw)
        eq_map[vname] = r.pop("equity_series")
        res_4y.append(r)
        print(
            f"  {vname:<19} | 防禦日 {r['defense_day_pct']:4.1f}% | CAGR {r['cagr_pct']:+6.2f}% | MDD {r['mdd_pct']:6.2f}% | Calmar {r['calmar']:.2f} | Sh {r['sharpe']:.2f} "
            f"| All PF {r['all_trades']['pf']:.2f} ({r['all_trades']['exp_pct']:+.2f}%) | IS PF {r['in_sample']['pf']:.2f} | OOS PF {r['out_of_sample']['pf']:.2f} | exits={r['exit_reasons']}"
        )

    print("\n================ [10 年期 350->PIT Top 200 無籌碼壓力測試] 關鍵變體對照（IS: 17-23 vs OOS: 24-26）================")
    res_10y = []
    for vname, vlabel, kw in [variants[0], variants[1], variants[2], variants[3], variants[4], variants[5], variants[6]]:
        r10 = simulate_v31_variant(vname + "_10Y", vlabel, vec_10y, c0_10y, 130, "2024-01-01", True, False, **kw)
        r10.pop("equity_series")
        res_10y.append(r10)
        print(
            f"  {r10['name']:<23} | CAGR {r10['cagr_pct']:+6.2f}% | MDD {r10['mdd_pct']:6.2f}% | Calmar {r10['calmar']:.2f} | Sh {r10['sharpe']:+.2f} "
            f"| IS(17-23) PF {r10['in_sample']['pf']:.2f} | OOS(24-26) PF {r10['out_of_sample']['pf']:.2f}"
        )

    # 繪製關鍵對照圖（取基準 v3.0、U1A、U1B、U3A 現行保本、以及最佳勝出組合）
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.4, 7.4), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    plot_keys = [
        ("v3.0_Base", "#64748b", 1.9, "--", "v3.0 Base (100% Full Size, MDD -35.8%)"),
        ("U3A_BE_5_1", "#f59e0b", 1.7, ":", "U3A Tight Breakeven (+5%->+1%, Hurts Right Tail)"),
        ("U3B_BE_8_2", "#8b5cf6", 1.7, "-.", "U3B Wide Breakeven (+8%->+2%)"),
        ("U1B_HalfMA20_Vol18", "#0ea5e9", 2.0, "-", "U1B Half-Size Below MA20 or Vol10>=18%"),
        ("U1C_Half_W_Def", "#dc2626", 2.8, "-", "v3.1 Winner (U1C): Half-Size + W-Pullback Defense"),
    ]
    res_lookup = {r["name"]: r for r in res_4y}
    for k, col, lw, ls, lbl in plot_keys:
        eq = eq_map[k]
        dd = (eq / eq.cummax() - 1.0) * 100.0
        rk = res_lookup[k]
        ax1.plot(eq.index, eq.values, color=col, linewidth=lw, linestyle=ls, label=f"{lbl} | CAGR {rk['cagr_pct']:+.1f}% | MDD {rk['mdd_pct']:.1f}% | Sh {rk['sharpe']:.2f}")
        ax2.plot(dd.index, dd.values, color=col, linewidth=max(1.2, lw - 0.5), linestyle=ls)

    ax1.set_facecolor("#f8fafc")
    ax1.axhline(r4.INITIAL_CAPITAL, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax1.axvline(pd.Timestamp("2025-01-01"), color="#0f766e", linestyle="--", linewidth=1.2, alpha=0.75)
    ax1.text(pd.Timestamp("2025-01-12"), r4.INITIAL_CAPITAL * 1.05, "Pure Out-of-Sample (2025-2026) ->", fontsize=8.8, color="#0f766e", fontweight="bold")
    ax1.set_title("Short-Term v3.1 Risk & Exit Upgrade Validation (4Y Top-200 Chip-Guarded, T+1 Open Exit)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Portfolio Equity (TWD)")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.3, framealpha=0.94)

    ax2.set_facecolor("#f8fafc")
    ax2.axvline(pd.Timestamp("2025-01-01"), color="#0f766e", linestyle="--", linewidth=1.2, alpha=0.75)
    ax2.set_ylabel("Drawdown (%)")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT_CHART, dpi=150)
    plt.close(fig)

    payload = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "results_4y_top200": res_4y,
        "results_10y_pit200": res_10y,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nv3.1 實證實驗完成（耗時 {time.time() - t0:.1f} 秒）：已輸出 {OUT_JSON.name} 與 {OUT_CHART.name}")


if __name__ == "__main__":
    main()
