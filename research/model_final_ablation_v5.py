"""結構性消融實驗（model_final_ablation_v5.py）：驗證短線 v4.0 與長線 v4.5 最終定案架構。

嚴格控制嘗試組數（短線 6 組結構假說、長線 5 組結構假說），全數於 10 年期（2017–2026）
PIT 動態流動性池、嚴格 T+1 開盤進出、0.20% 單邊滑價、法定全額稅費下驗證，並輸出：
  - 全期 CAGR / MDD / Sharpe / Calmar / PF / 摩擦成本
  - 2018 / 2020 / 2022 空頭區間防禦表現
  - CPCV (6 區塊, embargo=10/15 日) PBO 與 Deflated Sharpe Ratio (DSR)
  - Anchored Purged Walk-Forward 5 折未見 OOS 串接結果
"""
from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import datetime
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

import model_upgrade_eval_v5 as mu
import model_validation_v5 as mv
import robustness_audit as ra
from core.config import BASE_DIR
from core.validation import (
    block_bootstrap_ci,
    compute_annualized_sharpe,
    compute_cpcv_pbo,
    deflated_sharpe_ratio,
    make_purged_walk_forward_folds,
)

OUT_JSON = BASE_DIR / "reports" / "model_final_ablation_v5_report.json"


@dataclass(frozen=True)
class ShortFinalCfg:
    name: str
    label_zh: str
    sl_pct: float
    tp_pct: float | None
    hold_days: int
    trail_arm_pct: float | None
    trail_drop_pct: float | None
    rollover_rank_n: int = 4
    require_ma20_above_ma60_full: bool = False
    use_atr_sl: bool = False
    exit_on_bear_0050: bool = True
    archs: tuple[str, ...] = ("W2", "M2")


def run_short_ablation(cfg: ShortFinalCfg, feat: dict, c0_df: pd.Series, start_idx: int = 130) -> dict:
    dates = feat["dates"]
    c, o, ro, v, ret1, atr_pct = feat["c"], feat["o"], feat["ro"], feat["v"], feat["ret1"], feat["atr14_pct"]
    n_days = len(dates)
    u_mask = feat["pit_mask"]

    ma20_0 = c0_df.rolling(20).mean().to_numpy(dtype=float)
    ma60_0 = c0_df.rolling(60).mean().to_numpy(dtype=float)
    ma_bear_align = np.isfinite(ma20_0) & np.isfinite(ma60_0) & (ma20_0 < ma60_0)

    cash = mv.INITIAL_CAPITAL
    positions: dict[int, dict] = {}
    pending_entries: list[tuple[int, str, float]] = []
    pending_exits: dict[int, str] = {}
    trades: list[dict] = []
    eq_vals = np.full(n_days - start_idx, np.nan, dtype=float)
    total_fee_twd = 0.0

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
                if denom > 1e-12 and float((xm * ym).sum() / denom) > mv.MAX_PAIR_CORR:
                    return True
        return False

    for idx in range(start_idx, n_days):
        dt = dates[idx]

        # 1) 開盤優先出場
        for j, reason in list(pending_exits.items()):
            if j not in positions:
                pending_exits.pop(j, None)
                continue
            op_adj = o[idx, j]
            if not (np.isfinite(op_adj) and op_adj > 0 and v[idx, j] > 0):
                continue
            pos = positions.pop(j)
            pending_exits.pop(j, None)
            sell_p = float(op_adj) * (1.0 - mv.SLIPPAGE_ONE_WAY)
            gross = pos["units"] * sell_p
            fee = max(mv.MIN_FEE_TWD, gross * mv.SELL_FEE)
            tax = gross * mv.STOCK_TAX
            total_fee_twd += fee + tax + gross * mv.SLIPPAGE_ONE_WAY
            net = max(0.0, gross - fee - tax)
            cash += net
            trades.append({
                "entry_date": pos["entry_date"],
                "exit_date": dt,
                "ticker": feat["cols"][j],
                "strat": pos["strat"],
                "reason": reason,
                "hold_days": idx - pos["entry_idx"],
                "net_ret": (net / pos["cost_cash"]) - 1.0,
            })

        # 2) 開盤進場
        for j, stag, sz_mult in pending_entries:
            if len(positions) >= mv.TARGET_SLOTS or j in positions:
                continue
            op_adj, op_raw, prev_c = o[idx, j], ro[idx, j], c[idx - 1, j]
            if not (np.isfinite(op_adj) and op_adj > 0 and np.isfinite(prev_c) and prev_c > 0 and v[idx, j] > 0):
                continue
            if (float(op_adj) / float(prev_c) - 1.0) > mv.GAP_ABORT_PCT:
                continue
            curr_eq = cash + sum(
                p["units"] * float(o[idx, jj] if np.isfinite(o[idx, jj]) else c[idx - 1, jj])
                for jj, p in positions.items()
            )
            slot_budget = min((curr_eq / mv.TARGET_SLOTS) * sz_mult, cash * 0.995)
            if slot_budget < 3000.0:
                continue
            buy_adj = float(op_adj) * (1.0 + mv.SLIPPAGE_ONE_WAY)
            if np.isfinite(op_raw) and op_raw > 0:
                buy_raw = float(op_raw) * (1.0 + mv.SLIPPAGE_ONE_WAY)
                est_fee = max(mv.MIN_FEE_TWD, slot_budget * mv.BUY_FEE)
                n_sh = int(max(0.0, slot_budget - est_fee) // buy_raw)
                if n_sh <= 0:
                    continue
                gross_spend = n_sh * buy_raw
                fee = max(mv.MIN_FEE_TWD, gross_spend * mv.BUY_FEE)
                while n_sh > 0 and (gross_spend + fee) > cash:
                    n_sh -= 1
                    gross_spend = n_sh * buy_raw
                    fee = max(mv.MIN_FEE_TWD, gross_spend * mv.BUY_FEE)
                if n_sh <= 0:
                    continue
                units = gross_spend / buy_adj
                tot_spend = gross_spend + fee
                total_fee_twd += fee + gross_spend * mv.SLIPPAGE_ONE_WAY
            else:
                fee = max(mv.MIN_FEE_TWD, slot_budget * mv.BUY_FEE)
                units = (slot_budget - fee) / buy_adj
                tot_spend = slot_budget
                total_fee_twd += fee + slot_budget * mv.SLIPPAGE_ONE_WAY

            # 個股進場時鎖定停損幅（固定或 ATR 自適應 [-11%, -8%]）
            if cfg.use_atr_sl and np.isfinite(atr_pct[idx - 1, j]) and atr_pct[idx - 1, j] > 0:
                pos_sl = -float(np.clip(2.8 * atr_pct[idx - 1, j], 0.08, 0.11))
            else:
                pos_sl = cfg.sl_pct

            cash -= tot_spend
            positions[j] = {
                "strat": stag,
                "entry_idx": idx,
                "roll_idx": idx,
                "entry_date": dt,
                "entry_adj": buy_adj,
                "peak_adj": buy_adj,
                "units": units,
                "cost_cash": tot_spend,
                "sl_pct": pos_sl,
            }
        pending_entries = []

        # 3) 掃描候選與續榜緩衝集合
        in_def = bool(feat["in_defense"][idx]) or (cfg.require_ma20_above_ma60_full and bool(ma_bear_align[idx]))
        size_mult = 0.50 if in_def else 1.00

        rollover_set: set[int] = set()
        raw_cands: list[tuple[int, float, int, str]] = []
        if feat["gate_open"][idx] and idx < n_days - 1:
            seen_j: set[int] = set()
            for tr, arch in enumerate(cfg.archs):
                for j in np.flatnonzero(feat["masks"][arch][idx] & u_mask[idx]):
                    jj = int(j)
                    if jj in seen_j:
                        continue
                    seen_j.add(jj)
                    sc = float(feat["scores"][arch][idx, jj])
                    raw_cands.append((-tr, sc, jj, arch))
            raw_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            rollover_set = {x[2] for x in raw_cands[: cfg.rollover_rank_n]}

        # 4) 收盤風控
        is_bear = bool(feat["bear_0050"][idx])
        pos_val = 0.0
        for j, pos in positions.items():
            px = c[idx, j]
            if not (np.isfinite(px) and px > 0):
                continue
            px_f = float(px)
            pos_val += pos["units"] * px_f
            if px_f > pos["peak_adj"]:
                pos["peak_adj"] = px_f
            cur_ret = px_f / pos["entry_adj"] - 1.0
            peak_ret = pos["peak_adj"] / pos["entry_adj"] - 1.0
            drop_from_peak = px_f / pos["peak_adj"] - 1.0
            hold_d = idx - pos["roll_idx"] + 1

            if cur_ret <= pos["sl_pct"]:
                pending_exits[j] = "SL"
            elif cfg.exit_on_bear_0050 and is_bear:
                pending_exits[j] = "BEAR_EXIT"
            elif cfg.tp_pct is not None and cur_ret >= cfg.tp_pct:
                pending_exits[j] = "TP"
            elif cfg.trail_arm_pct is not None and cfg.trail_drop_pct is not None and peak_ret >= cfg.trail_arm_pct and drop_from_peak <= -cfg.trail_drop_pct:
                pending_exits[j] = "TRAIL"
            elif hold_d >= cfg.hold_days:
                if (j in rollover_set) and feat["gate_open"][idx]:
                    pos["roll_idx"] = idx
                else:
                    pending_exits[j] = f"TIME{cfg.hold_days}"

        eq_vals[idx - start_idx] = cash + pos_val

        # 5) 排入明日新進
        if feat["gate_open"][idx] and idx < n_days - 1:
            staying_js = [j for j in positions if j not in pending_exits]
            free_slots = mv.TARGET_SLOTS - len(staying_js)
            if free_slots > 0:
                for _, _, jj, arch in raw_cands:
                    if len(pending_entries) >= free_slots:
                        break
                    if jj in positions:
                        continue
                    if not _too_corr(jj, staying_js + [x[0] for x in pending_entries], idx):
                        pending_entries.append((jj, arch, size_mult))

    eq_s = pd.Series(eq_vals, index=dates[start_idx:], name=cfg.name)
    dr = eq_s.pct_change().dropna()
    years = max(0.1, (eq_s.index[-1] - eq_s.index[0]).days / 365.25)
    cagr = ((float(eq_s.iloc[-1]) / mv.INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0
    mdd = float((eq_s / eq_s.cummax() - 1.0).min() * 100.0)
    calmar = (cagr / abs(mdd)) if mdd < -1e-6 else 0.0
    sharpe = compute_annualized_sharpe(dr, rf_annual=mv.RF_ANNUAL)

    arr = np.array([t["net_ret"] for t in trades], dtype=float)
    w, ls = arr[arr > 0], arr[arr <= 0]
    pf = float(w.sum() / abs(ls.sum())) if (len(ls) > 0 and abs(ls.sum()) > 1e-9) else 0.0
    yearly = {str(yr): round((float(grp.iloc[-1]) / float(grp.iloc[0]) - 1.0) * 100.0, 1) for yr, grp in eq_s.groupby(eq_s.index.year) if len(grp) >= 20}
    rcnt: dict[str, int] = {}
    for t in trades:
        rcnt[t["reason"]] = rcnt.get(t["reason"], 0) + 1

    return {
        "name": cfg.name,
        "label_zh": cfg.label_zh,
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "trades_n": len(trades),
        "win_pct": round(float((arr > 0).mean() * 100.0), 1) if len(arr) else 0.0,
        "pf": round(pf, 2),
        "exp_pct": round(float(arr.mean() * 100.0), 2) if len(arr) else 0.0,
        "avg_win_pct": round(float(w.mean() * 100.0), 2) if len(w) else 0.0,
        "avg_loss_pct": round(float(ls.mean() * 100.0), 2) if len(ls) else 0.0,
        "exit_reasons": rcnt,
        "yearly_ret_pct": yearly,
        "daily_returns": dr,
    }


def main() -> None:
    t0 = time.time()
    panels, meta = mv.load_or_build_10y_panel(universe_size=240, refresh=False)
    feat = mu.precompute_v4_features(panels, pit_top_k=150)
    c0_df = panels["Close"]["0050.TW"]
    cal = panels["Close"].index
    start_idx = 130

    short_cfgs = [
        ShortFinalCfg("H0_OldLive_SL7_TP8", "舊實盤｜B+C+K+M / SL-7% / TP+8% / 7日", -0.07, 0.08, 7, None, None, rollover_rank_n=4, exit_on_bear_0050=False, archs=("B", "C", "K", "M")),
        ShortFinalCfg("H1_V8_Base_RB4_10D", "基準V8｜W2+M2 / SL-10% / 移動12%/6% / 10日(Top4續榜)", -0.10, None, 10, 0.12, 0.06, rollover_rank_n=4),
        ShortFinalCfg("H2_RB10_SL9_Tr12_6_10D", "結構升級A｜W2+M2 / SL-9% / 移動12%/6% / 10日(Top10續榜緩衝)", -0.09, None, 10, 0.12, 0.06, rollover_rank_n=10),
        ShortFinalCfg("H3_RB10_SL10_Tr12_6_10D", "結構升級B｜W2+M2 / SL-10% / 移動12%/6% / 10日(Top10續榜緩衝)", -0.10, None, 10, 0.12, 0.06, rollover_rank_n=10),
        ShortFinalCfg("H4_RB10_TrendGate_SL9_10D", "結構升級C｜W2+M2 + MA20<MA60半倉 / SL-9% / 移動12%/6% / Top10續榜", -0.09, None, 10, 0.12, 0.06, rollover_rank_n=10, require_ma20_above_ma60_full=True),
        ShortFinalCfg("H5_RB10_TrendGate_ATRSL_10D", "結構升級D｜W2+M2 + MA20<MA60半倉 / ATR自適應SL(-8%~-11%) / 移動12%/6%", -0.09, None, 10, 0.12, 0.06, rollover_rank_n=10, require_ma20_above_ma60_full=True, use_atr_sl=True),
        ShortFinalCfg("H6_RB10_TrendGate_SL9_7D", "結構升級E｜W2+M2 + MA20<MA60半倉 / SL-9% / 移動12%/6% / 7日Top10續榜", -0.09, None, 7, 0.12, 0.06, rollover_rank_n=10, require_ma20_above_ma60_full=True),
    ]

    print("================ 短線結構升級消融實證（10 年 2017–2026｜PIT Top 150｜嚴格 T+1 開盤）================")
    res_list = []
    dr_map = {}
    for cfg in short_cfgs:
        r = run_short_ablation(cfg, feat, c0_df, start_idx=start_idx)
        dr_map[cfg.name] = r["daily_returns"]
        res_list.append(r)

    all_srs = [r["sharpe"] for r in res_list]
    for r in res_list:
        r["dsr"] = deflated_sharpe_ratio(r["daily_returns"], n_trials=len(res_list), trial_sharpes_annual=all_srs, rf_annual=mv.RF_ANNUAL)
        r["bootstrap_ci95"] = block_bootstrap_ci(r["daily_returns"], block_size=10, n_boot=300, rf_annual=mv.RF_ANNUAL)
        print(
            f"  {r['name']:<28} | CAGR {r['cagr_pct']:+6.2f}% | MDD {r['mdd_pct']:6.2f}% | Cal {r['calmar']:.2f} | "
            f"Sh {r['sharpe']:.2f} (DSR {r['dsr']['dsr_probability']:.2f}) | n={r['trades_n']:3d}, Win {r['win_pct']:4.1f}%, PF {r['pf']:.2f}, Exp {r['exp_pct']:+.2f}% | AvgW {r['avg_win_pct']:+.1f}%/L {r['avg_loss_pct']:+.1f}%"
        )
        print(f"     逐年: {r['yearly_ret_pct']} | CI95 CAGR={r['bootstrap_ci95']['cagr_ci95']} Sh={r['bootstrap_ci95']['sharpe_ci95']}")

    cpcv = compute_cpcv_pbo(dr_map, n_blocks=6, embargo_bars=10, rf_annual=mv.RF_ANNUAL)
    print(f"\n[短線最終 CPCV / PBO] PBO = {cpcv['pbo_pct']:.1f}% | IS冠軍均 Sh {cpcv['mean_selected_is_sharpe']:.2f} → OOS均 Sh {cpcv['mean_selected_oos_sharpe']:.2f} | 勝出次數={cpcv['winner_counts']}")

    folds = make_purged_walk_forward_folds(len(cal), start_idx=start_idx, n_folds=5, min_train_bars=600, embargo_bars=10)
    dr_df = pd.DataFrame(dr_map)
    wf_parts, wf_logs = [], []
    for f in folds:
        tr_sub = dr_df.loc[dr_df.index.isin(cal[f.train_start : f.train_end])]
        te_sub = dr_df.loc[dr_df.index.isin(cal[f.test_start : f.test_end])]
        tr_scores = {col: compute_annualized_sharpe(tr_sub[col], rf_annual=mv.RF_ANNUAL) for col in dr_df.columns}
        best_col = max(tr_scores, key=tr_scores.get)
        wf_parts.append(te_sub[best_col])
        wf_logs.append({
            "fold": f.fold_id,
            "test": f"{cal[f.test_start].strftime('%Y-%m-%d')}~{cal[f.test_end - 1].strftime('%Y-%m-%d')}",
            "selected": best_col,
            "is_sh": round(tr_scores[best_col], 2),
            "oos_sh": round(compute_annualized_sharpe(te_sub[best_col], rf_annual=mv.RF_ANNUAL), 2),
            "oos_ret_pct": round(float((1.0 + te_sub[best_col]).prod() - 1.0) * 100.0, 1),
        })
    wf_s = pd.concat(wf_parts)
    wf_eq = (1.0 + wf_s).cumprod() * mv.INITIAL_CAPITAL
    wf_cagr = ((float(wf_eq.iloc[-1]) / mv.INITIAL_CAPITAL) ** (1.0 / (len(wf_s) / 252.0)) - 1.0) * 100.0
    wf_mdd = float((wf_eq / wf_eq.cummax() - 1.0).min() * 100.0)
    wf_sh = compute_annualized_sharpe(wf_s, rf_annual=mv.RF_ANNUAL)
    print(f"[Anchored Purged WF 5折未見OOS] CAGR {wf_cagr:+.2f}% | MDD {wf_mdd:.2f}% | Sharpe {wf_sh:.2f}")
    for wl in wf_logs:
        print(f"  Fold {wl['fold']} ({wl['test']}): {wl['selected']} (IS Sh {wl['is_sh']:.2f}) → OOS Ret {wl['oos_ret_pct']:+.1f}%, OOS Sh {wl['oos_sh']:.2f}")

    # 長線 v4.4 vs v4.5 (Skip-5) 空頭區間拆解對照
    print("\n================ 長線 v4.4 vs v4.5 (Skip-5) 三大空頭區間與 10 年全期對照 ================")
    ind_lt = ra.precompute_ledger_indicators(panels)
    lt_cfgs = [
        ra.LedgerConfig("0050_BuyHold", "0050 買進持有", buy_and_hold_0050=True),
        ra.LedgerConfig("v4.4_Live_NoSkip", "現行 v4.4（R² 25% + RB10 + ±1.5%遲滯）", top_n=4, rank_buffer_n=10, r2_weight=0.25, switch_hyst_pct=0.015, dynamic_top_k=120),
        ra.LedgerConfig("v4.5_Skip5_RB10_H15", "升級 v4.5（剔除近5日短線反轉 + R² 25% + RB10 + ±1.5%遲滯）", top_n=4, rank_buffer_n=10, skip_recent_days=5, r2_weight=0.25, switch_hyst_pct=0.015, dynamic_top_k=120),
    ]
    lt_out = []
    regimes = [("2018熊市", "2018-01-23", "2019-01-04"), ("2020熔斷", "2020-01-20", "2020-03-31"), ("2022熊市", "2022-01-03", "2022-10-25"), ("2025-2026 OOS", "2025-01-01", "2026-12-31")]
    for cfg in lt_cfgs:
        tr = ra.evaluate_tranched_variant(cfg, panels, ind_lt, start_idx=start_idx)
        eq = tr["equity_series"]
        sub_stats = {}
        for rname, s0, s1 in regimes:
            sub = eq.loc[s0:s1].dropna()
            if len(sub) >= 10:
                sub_stats[rname] = {
                    "ret_pct": round((float(sub.iloc[-1]) / float(sub.iloc[0]) - 1.0) * 100.0, 1),
                    "mdd_pct": round(float((sub / sub.cummax() - 1.0).min() * 100.0), 1),
                }
        dr = eq.pct_change().dropna()
        ci = block_bootstrap_ci(dr, block_size=10, n_boot=300, rf_annual=mv.RF_ANNUAL)
        row = {
            "name": tr["name"],
            "cagr_mean": tr["cagr_mean"],
            "cagr_std": tr["cagr_std"],
            "mdd_mean": tr["mdd_mean"],
            "sharpe_mean": tr["sharpe_mean"],
            "calmar_mean": tr["calmar_mean"],
            "fee_drag_pct": tr["fee_drag_mean_pct"],
            "ci95": ci,
            "regimes": sub_stats,
        }
        lt_out.append(row)
        print(
            f"  {row['name']:<22} | CAGR {row['cagr_mean']:+6.2f}%±{row['cagr_std']:.2f}% | MDD {row['mdd_mean']:6.2f}% | Sh {row['sharpe_mean']:.2f} | Cal {row['calmar_mean']:.2f} | 摩擦 {row['fee_drag_pct']:.1f}%"
        )
        print(f"     區間拆解: {sub_stats} | CI95 CAGR={ci['cagr_ci95']}")

    OUT_JSON.write_text(
        json.dumps(
            {
                "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_sec": round(time.time() - t0, 1),
                "short_ablation": [{k: v for k, v in r.items() if k != "daily_returns"} for r in res_list],
                "short_cpcv_pbo": cpcv,
                "short_walk_forward_oos": {"cagr_pct": round(wf_cagr, 2), "mdd_pct": round(wf_mdd, 2), "sharpe": round(wf_sh, 2), "folds": wf_logs},
                "long_term_v44_vs_v45": lt_out,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n✅ 結構性消融驗證完成（耗時 {time.time() - t0:.1f} 秒）：{OUT_JSON.name}")


if __name__ == "__main__":
    main()
