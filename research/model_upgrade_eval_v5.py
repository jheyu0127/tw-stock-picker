"""短線 v4.0 升級（剔除負期望追價 B/C/K ＋ 風險調整品質動能 ＋ 放寬停損利）與長線 v4.5（Skip-5）10 年嚴格 CPCV/WF 實證（model_upgrade_eval_v5.py）。

直接讀取本地快取 clean_full_ohlcv_10y_n240.pkl（零重複下載），嚴格維持：
  - Point-in-Time 動態流動性入池（短線 Top 150 / 長線 Top 120）
  - 嚴格 T+1 開盤進場與 T+1 開盤出場（含 0.20% 單邊滑價、全額法定手續費與 0.30% 證交稅）
  - 10 年完整涵蓋 2018 / 2020 / 2022 空頭與 2023–2026 多頭
  - CPCV (C(6,3)=20) PBO、Deflated Sharpe Ratio (DSR) 與 Anchored Purged Walk-Forward 5 折未見 OOS 串接檢定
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

import model_validation_v5 as mv
import robustness_audit as ra
from core.config import BASE_DIR
from core.validation import (
    block_bootstrap_ci,
    compute_annualized_sharpe,
    compute_cpcv_pbo,
    deflated_sharpe_ratio,
    make_purged_walk_forward_folds,
    probabilistic_sharpe_ratio,
)

OUT_JSON = BASE_DIR / "reports" / "model_upgrade_eval_v5_report.json"


def precompute_v4_features(panels: dict[str, pd.DataFrame], pit_top_k: int = 150) -> dict:
    """擴展特徵：新增 20/60 日年化波動率、風險調整品質動能（Clenow / Sharpe Momentum）與相對 0050 強度。"""
    feat = mv.precompute_short_term_features(panels, pit_top_k=pit_top_k)
    c_df = panels["Close"]
    o_df = panels["Open"]
    rc_df = panels["RawClose"]
    tv_df = panels["Turnover"]
    ret1_df = c_df.pct_change()
    cols = list(c_df.columns)
    sat_mask_1d = np.array([tk != "0050.TW" for tk in cols], dtype=bool)

    c = feat["c"]
    o = feat["o"]
    rc = feat["rc"]
    ret1 = feat["ret1"]
    unbounded_20d = (ret1_df.abs() > 0.115).rolling(20, min_periods=1).max().fillna(0.0).to_numpy(dtype=float) > 0.5
    ma20 = c_df.rolling(20).mean().to_numpy(dtype=float)
    ma60 = c_df.rolling(60).mean().to_numpy(dtype=float)
    avg_val_20 = tv_df.rolling(20).mean().to_numpy(dtype=float)
    bias20 = (c_df / c_df.rolling(20).mean() - 1.0).to_numpy(dtype=float)
    bias60 = (c_df / c_df.rolling(60).mean() - 1.0).to_numpy(dtype=float)

    # 經典 Skip-5 動能（剔除近 5 日短線過度反轉噪音）
    c_skip5 = c_df.shift(5)
    mom60_skip5 = (c_skip5 / c_df.shift(65) - 1.0).to_numpy(dtype=float)
    mom120_skip5 = (c_skip5 / c_df.shift(125) - 1.0).to_numpy(dtype=float)
    mom60_raw = (c_df / c_df.shift(60) - 1.0).to_numpy(dtype=float)
    mom120_raw = (c_df / c_df.shift(120) - 1.0).to_numpy(dtype=float)
    ret5 = (c_df / c_df.shift(5) - 1.0).to_numpy(dtype=float)

    # 相對大盤 0050 強弱（RS60 > 0）與 20/60 日年化波動率（低波品質動能）
    c0_mom60 = (c_df["0050.TW"] / c_df["0050.TW"].shift(60) - 1.0).to_numpy(dtype=float)[:, None]
    rs60 = mom60_raw - c0_mom60
    vol60 = (ret1_df.rolling(60).std() * np.sqrt(252.0)).to_numpy(dtype=float)
    r2_60 = np.nan_to_num(ra.compute_rolling_r2_60(np.log(c_df.where(c_df > 0))).to_numpy(dtype=float), nan=0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        base_elig = (
            sat_mask_1d[None, :]
            & (~unbounded_20d)
            & np.isfinite(c) & np.isfinite(o) & np.isfinite(rc)
            & (rc >= 20.0) & (rc <= 1500.0)
            & np.isfinite(avg_val_20) & (avg_val_20 >= mv.MIN_AVG_VAL_20)
            & np.isfinite(ma20) & np.isfinite(ma60) & np.isfinite(mom60_raw) & np.isfinite(bias60) & np.isfinite(ret1)
            & (ret1 >= -0.085) & (ret1 <= 0.085)
        )
        m120_s5 = np.where(np.isfinite(mom120_skip5), mom120_skip5, mom60_skip5)
        m120_r = np.where(np.isfinite(mom120_raw), mom120_raw, mom60_raw)
        vol_safe = np.clip(np.where(np.isfinite(vol60), vol60, 0.45), 0.18, 1.20)

        # 風險調整 Skip-5 品質動能（受 Clenow / Sharpe Momentum 啟發：高趨勢平滑度 + 低雜訊波動）
        qual_mom_s5 = (0.60 * mom60_skip5 + 0.40 * m120_s5) * (0.75 + 0.25 * r2_60)
        risk_adj_mom = qual_mom_s5 / vol_safe

        # W2：強勢多頭五日淺回檔（相對大盤強勢 + 不追高乖離 + 5日微回檔）
        feat["masks"]["W2"] = (
            base_elig & (c > ma20) & (ma20 > ma60)
            & np.isfinite(mom60_skip5) & (mom60_skip5 > 0.10)
            & np.isfinite(rs60) & (rs60 > 0.0)
            & np.isfinite(ret5) & (ret5 <= 0.01) & (ret5 >= -0.08)
            & (bias60 <= 0.25) & (bias20 <= 0.06)
        )
        feat["scores"]["W2"] = 95.0 + risk_adj_mom * 35.0

        # M2：風險調整品質動能領頭羊（剔除近 5 日過熱，優先趨勢平滑且低雜訊之相對強勢領頭股）
        feat["masks"]["M2"] = (
            base_elig & (c > ma20) & (ma20 > ma60)
            & np.isfinite(mom60_skip5) & (mom60_skip5 > 0.05)
            & np.isfinite(rs60) & (rs60 > 0.0)
            & (bias60 <= 0.28) & (bias20 <= 0.10)
        )
        feat["scores"]["M2"] = 80.0 + risk_adj_mom * 40.0

        # M_Raw：純品質動能（沿用原 M 但排除 B/C/K 追價雜訊）
        qual_mom_raw = (0.65 * mom60_raw + 0.35 * m120_r) * (0.75 + 0.25 * r2_60)
        feat["masks"]["M_CLEAN"] = base_elig & (c > ma20) & (ma20 > ma60) & (mom60_raw > 0.05) & (bias60 <= 0.28)
        feat["scores"]["M_CLEAN"] = 80.0 + qual_mom_raw * 85.0

    # 計算 0050 是否跌破季線（供空頭緊急清倉／緊縮保護測試）
    c0 = c_df["0050.TW"].to_numpy(dtype=float)
    ma60_0 = c_df["0050.TW"].rolling(60).mean().to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        feat["bear_0050"] = np.isfinite(c0) & np.isfinite(ma60_0) & (c0 < ma60_0 * 0.985)
    return feat


@dataclass(frozen=True)
class ShortV4Config:
    name: str
    label_zh: str
    archs_bull: tuple[str, ...]
    archs_def: tuple[str, ...]
    sl_pct: float
    tp_pct: float | None
    hold_days: int
    trail_arm_pct: float | None = None
    trail_drop_pct: float | None = None
    be_arm_pct: float | None = None
    be_exit_pct: float | None = None
    exit_on_bear_0050: bool = False
    allow_rollover: bool = True
    use_defense_half: bool = True


def simulate_short_v4(cfg: ShortV4Config, feat: dict, start_idx: int = 130) -> dict:
    """零前視 T+1 開盤進出＋零股整數取整＋相關係數去重之短線 v4.0 模擬器。"""
    dates = feat["dates"]
    c, o, ro, v, ret1 = feat["c"], feat["o"], feat["ro"], feat["v"], feat["ret1"]
    n_days = len(dates)
    u_mask = feat["pit_mask"]

    cash = mv.INITIAL_CAPITAL
    positions: dict[int, dict] = {}
    pending_entries: list[tuple[int, str, float]] = []
    pending_exits: dict[int, str] = {}
    trades: list[dict] = []
    eq_vals = np.full(n_days - start_idx, np.nan, dtype=float)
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
            else:
                fee = max(mv.MIN_FEE_TWD, slot_budget * mv.BUY_FEE)
                units = (slot_budget - fee) / buy_adj
                tot_spend = slot_budget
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
            }
        pending_entries = []

        # 3) 掃描候選
        in_def = bool(feat["in_defense"][idx]) and cfg.use_defense_half
        size_mult = 0.50 if in_def else 1.00
        active_archs = cfg.archs_def if in_def else cfg.archs_bull

        today_top4_set: set[int] = set()
        raw_cands: list[tuple[int, float, int, str]] = []
        if feat["gate_open"][idx] and idx < n_days - 1:
            open_days += 1
            seen_j: set[int] = set()
            for tr, arch in enumerate(active_archs):
                for j in np.flatnonzero(feat["masks"][arch][idx] & u_mask[idx]):
                    jj = int(j)
                    if jj in seen_j:
                        continue
                    seen_j.add(jj)
                    sc = float(feat["scores"][arch][idx, jj])
                    raw_cands.append((-tr, sc, jj, arch))
            raw_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            dedup_js: list[int] = []
            for _, _, jj, _ in raw_cands:
                if len(dedup_js) >= mv.TARGET_SLOTS:
                    break
                if not _too_corr(jj, dedup_js, idx):
                    dedup_js.append(jj)
            today_top4_set = set(dedup_js)
            if len(dedup_js) >= mv.TARGET_SLOTS:
                fill4_days += 1

        # 4) 收盤風控與估值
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

            if cur_ret <= cfg.sl_pct:
                pending_exits[j] = "SL"
            elif cfg.exit_on_bear_0050 and is_bear:
                pending_exits[j] = "BEAR_EXIT"
            elif cfg.tp_pct is not None and cur_ret >= cfg.tp_pct:
                pending_exits[j] = "TP"
            elif cfg.be_arm_pct is not None and cfg.be_exit_pct is not None and peak_ret >= cfg.be_arm_pct and cur_ret <= cfg.be_exit_pct:
                pending_exits[j] = "BE"
            elif cfg.trail_arm_pct is not None and cfg.trail_drop_pct is not None and peak_ret >= cfg.trail_arm_pct and drop_from_peak <= -cfg.trail_drop_pct:
                pending_exits[j] = "TRAIL"
            elif hold_d >= cfg.hold_days:
                if cfg.allow_rollover and (j in today_top4_set) and feat["gate_open"][idx]:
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
    psr = probabilistic_sharpe_ratio(dr, benchmark_sr_annual=0.0, rf_annual=mv.RF_ANNUAL)

    arr = np.array([t["net_ret"] for t in trades], dtype=float)
    w, ls = arr[arr > 0], arr[arr <= 0]
    pf = float(w.sum() / abs(ls.sum())) if (len(ls) > 0 and abs(ls.sum()) > 1e-9) else 0.0
    yearly = {}
    for yr, grp in eq_s.groupby(eq_s.index.year):
        if len(grp) >= 20:
            yearly[str(yr)] = round((float(grp.iloc[-1]) / float(grp.iloc[0]) - 1.0) * 100.0, 1)

    reason_cnt: dict[str, int] = {}
    for t in trades:
        reason_cnt[t["reason"]] = reason_cnt.get(t["reason"], 0) + 1

    return {
        "name": cfg.name,
        "label_zh": cfg.label_zh,
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "psr": round(psr, 4),
        "fill4_pct": round(fill4_days / max(1, open_days) * 100.0, 1),
        "trades": {
            "n": len(trades),
            "win_pct": round(float((arr > 0).mean() * 100.0), 1) if len(arr) else 0.0,
            "pf": round(pf, 2),
            "exp_pct": round(float(arr.mean() * 100.0), 2) if len(arr) else 0.0,
            "avg_win_pct": round(float(w.mean() * 100.0), 2) if len(w) else 0.0,
            "avg_loss_pct": round(float(ls.mean() * 100.0), 2) if len(ls) else 0.0,
        },
        "exit_reasons": reason_cnt,
        "yearly_ret_pct": yearly,
        "daily_returns": dr,
    }


def main() -> None:
    t0 = time.time()
    panels, meta = mv.load_or_build_10y_panel(universe_size=240, refresh=False)
    feat = precompute_v4_features(panels, pit_top_k=150)
    cal = panels["Close"].index
    start_idx = 130

    configs = [
        ShortV4Config("V0_OldLive_BCKM_SL7_TP8", "舊實盤｜B+C+K+M / SL-7% / TP+8% / 7日", ("B", "C", "K", "M"), ("B", "C", "K", "W", "M"), -0.07, 0.08, 7, be_arm_pct=0.08, be_exit_pct=0.02),
        ShortV4Config("V1_Oldv31_BCKM_SL7_NoTP", "舊v3.1｜B+C+K+M / SL-7% / 無TP / 7日", ("B", "C", "K", "M"), ("B", "C", "K", "W", "M"), -0.07, None, 7),
        ShortV4Config("V2_WM_SL9_TP15_Tr10_5_7D", "去追價A｜W+M_CLEAN / SL-9% / TP+15% / 移動10%/5% / 7日", ("W", "M_CLEAN"), ("W", "M_CLEAN"), -0.09, 0.15, 7, trail_arm_pct=0.10, trail_drop_pct=0.05),
        ShortV4Config("V3_WM_SL9_NoTP_Tr12_6_10D", "去追價B｜W+M_CLEAN / SL-9% / 無硬頂 / 移動12%/6% / 10日", ("W", "M_CLEAN"), ("W", "M_CLEAN"), -0.09, None, 10, trail_arm_pct=0.12, trail_drop_pct=0.06),
        ShortV4Config("V4_W2M2_SL9_TP15_Tr12_6_10D", "v4.0A｜W2+M2風險調整Skip5 / SL-9% / TP+15% / 移動12%/6% / 10日", ("W2", "M2"), ("W2", "M2"), -0.09, 0.15, 10, trail_arm_pct=0.12, trail_drop_pct=0.06),
        ShortV4Config("V5_W2M2_SL9_NoTP_Tr12_6_10D", "v4.0B｜W2+M2風險調整Skip5 / SL-9% / 無硬頂 / 移動12%/6% / 10日", ("W2", "M2"), ("W2", "M2"), -0.09, None, 10, trail_arm_pct=0.12, trail_drop_pct=0.06),
        ShortV4Config("V6_W2M2_SL10_NoTP_Tr12_6_10D", "v4.0C｜W2+M2風險調整Skip5 / SL-10% / 無硬頂 / 移動12%/6% / 10日", ("W2", "M2"), ("W2", "M2"), -0.10, None, 10, trail_arm_pct=0.12, trail_drop_pct=0.06),
        ShortV4Config("V7_W2M2_SL9_BearExit_Tr12_6_10D", "v4.0D｜W2+M2 + 0050破季線清倉 / SL-9% / 移動12%/6% / 10日", ("W2", "M2"), ("W2", "M2"), -0.09, None, 10, trail_arm_pct=0.12, trail_drop_pct=0.06, exit_on_bear_0050=True),
        ShortV4Config("V8_W2M2_SL10_BearExit_Tr12_6_10D", "v4.0E｜W2+M2 + 0050破季線清倉 / SL-10% / 移動12%/6% / 10日", ("W2", "M2"), ("W2", "M2"), -0.10, None, 10, trail_arm_pct=0.12, trail_drop_pct=0.06, exit_on_bear_0050=True),
        ShortV4Config("V9_W2M2_SL9_BearExit_Tr10_5_7D", "v4.0F｜W2+M2 + 0050破季線清倉 / SL-9% / 移動10%/5% / 7日", ("W2", "M2"), ("W2", "M2"), -0.09, None, 7, trail_arm_pct=0.10, trail_drop_pct=0.05, exit_on_bear_0050=True),
    ]

    print("================ 短線 v4.0 升級實證（10 年 2017–2026｜PIT Top 150｜嚴格 T+1 開盤進出）================")
    results = []
    dr_map: dict[str, pd.Series] = {}
    for cfg in configs:
        r = simulate_short_v4(cfg, feat, start_idx=start_idx)
        dr_map[cfg.name] = r["daily_returns"]
        results.append(r)

    all_srs = [r["sharpe"] for r in results]
    for r in results:
        r["dsr"] = deflated_sharpe_ratio(r["daily_returns"], n_trials=len(results), trial_sharpes_annual=all_srs, rf_annual=mv.RF_ANNUAL)
        r["bootstrap_ci95"] = block_bootstrap_ci(r["daily_returns"], block_size=10, n_boot=300, rf_annual=mv.RF_ANNUAL)
        print(
            f"  {r['name']:<32} | CAGR {r['cagr_pct']:+6.2f}% | MDD {r['mdd_pct']:6.2f}% | Cal {r['calmar']:.2f} | "
            f"Sh {r['sharpe']:.2f} (DSR {r['dsr']['dsr_probability']:.2f}) | n={r['trades']['n']:4d}, Win {r['trades']['win_pct']:4.1f}%, PF {r['trades']['pf']:.2f}, Exp {r['trades']['exp_pct']:+.2f}% | Fill4 {r['fill4_pct']:4.1f}%"
        )
        print(f"     逐年報酬: {r['yearly_ret_pct']} | CI95 CAGR={r['bootstrap_ci95']['cagr_ci95']} Sh={r['bootstrap_ci95']['sharpe_ci95']}")

    cpcv = compute_cpcv_pbo(dr_map, n_blocks=6, embargo_bars=10, rf_annual=mv.RF_ANNUAL)
    print(f"\n[短線 v4.0 CPCV / PBO] PBO = {cpcv['pbo_pct']:.1f}% | IS冠軍均 Sh {cpcv['mean_selected_is_sharpe']:.2f} → OOS均 Sh {cpcv['mean_selected_oos_sharpe']:.2f} | 勝出次數={cpcv['winner_counts']}")

    # Anchored Purged Walk-Forward（5 折未見 OOS 串接）
    folds = make_purged_walk_forward_folds(len(cal), start_idx=start_idx, n_folds=5, min_train_bars=600, embargo_bars=10)
    dr_df = pd.DataFrame(dr_map)
    wf_parts = []
    wf_logs = []
    for f in folds:
        tr_dates = cal[f.train_start : f.train_end]
        te_dates = cal[f.test_start : f.test_end]
        tr_sub = dr_df.loc[dr_df.index.isin(tr_dates)]
        te_sub = dr_df.loc[dr_df.index.isin(te_dates)]
        tr_scores = {col: compute_annualized_sharpe(tr_sub[col], rf_annual=mv.RF_ANNUAL) for col in dr_df.columns}
        best_col = max(tr_scores, key=tr_scores.get)
        wf_parts.append(te_sub[best_col])
        wf_logs.append({
            "fold": f.fold_id,
            "test": f"{te_dates[0].strftime('%Y-%m-%d')}~{te_dates[-1].strftime('%Y-%m-%d')}",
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

    # 儲存結果
    cleaned = [{k: v for k, v in r.items() if k != "daily_returns"} for r in results]
    OUT_JSON.write_text(
        json.dumps(
            {
                "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_sec": round(time.time() - t0, 1),
                "short_v4_results": cleaned,
                "cpcv_pbo": cpcv,
                "walk_forward_oos": {
                    "cagr_pct": round(wf_cagr, 2),
                    "mdd_pct": round(wf_mdd, 2),
                    "sharpe": round(wf_sh, 2),
                    "folds": wf_logs,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n✅ 完成（耗時 {time.time() - t0:.1f} 秒）：{OUT_JSON.name}")


if __name__ == "__main__":
    main()
