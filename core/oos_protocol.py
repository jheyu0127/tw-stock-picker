"""2027+ 未碰觸樣本外（Untouched OOS Holdout）鎖定協議與回測基準常數（core/oos_protocol.py）。

為防範在同一段 2017–2026 十年歷史資料上反覆調參所累積的 data-snooping / 多重檢定過擬合風險：
  1. 明確劃分「已開發驗證區間（2017-07-01 ~ 2026-12-31）」與「不可回灌調參之 2027+ 實盤驗證窗口（2027-01-01 起）」。
  2. 鎖定長線 v4.5 與短線 v4.0 核准上線參數並產生 SHA-256 指紋，於 CI 與每月偏差報告自動檢核是否發生未核准之參數漂移。
  3. 集中保存 10 年 PIT 去重複回測基準數值，作為每月「實盤 vs 回測預期」偏差報告之對照標竿。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

DEV_SAMPLE_START = "2017-07-01"
DEV_SAMPLE_END = "2026-12-31"
UNTOUCHED_OOS_START = "2027-01-01"

# 長線雙引擎 v4.5 核准鎖定參數（2027+ 實盤樣本外驗證期間禁止隨意調參）
LONG_TERM_V45_FROZEN_PARAMS: dict[str, Any] = {
    "version": "4.5",
    "core_ratio": 0.50,
    "sat_ratio": 0.50,
    "top_n": 4,
    "rank_buffer_hold_n": 10,
    "skip_recent_days": 5,
    "trend_r2_subweight": 0.25,
    "switch_hyst_pct": 0.015,
    "weight_mom": 0.60,
    "weight_rev": 0.40,
    "weight_trust": 0.00,
    "max_bias_60": 0.35,
    "max_pair_corr": 0.75,
    "disaster_sl_pct": 0.20,
}

# 短線波段 v4.0 核准鎖定參數（2027+ 實盤樣本外驗證期間禁止隨意調參）
SHORT_TERM_V40_FROZEN_PARAMS: dict[str, Any] = {
    "version": "4.0",
    "max_picks": 4,
    "rollover_rank_n": 10,
    "close_sl_pct": 0.10,
    "tp_ref_pct": 0.16,
    "trail_arm_pct": 0.12,
    "trail_drop_pct": 0.06,
    "hold_trading_days": 10,
    "max_short_corr": 0.70,
    "bear_0050_ma60_buf": 0.985,
    "defense_vol10_pct": 18.0,
    "high_vol10_gate_pct": 25.0,
}

# 10 年期（2017-07 ~ 2026-12）PIT 去重複／零前視實證基準（來源：README / reports/model_*_v5_report.json）
LONG_TERM_V45_BASELINE: dict[str, Any] = {
    "strategy_name": "長線雙引擎 v4.5 (Skip-5)",
    "backtest_window": "2017-07 ~ 2026-12",
    "cagr_pct": 21.34,
    "cagr_rebalance_day_std_pct": 2.60,
    "mdd_pct": -31.33,
    "sharpe": 0.95,
    "dsr": 1.00,
    "calmar": 0.69,
    "benchmark_0050_cagr_pct": 20.69,
    "benchmark_0050_mdd_pct": -33.83,
    "min_oos_months_for_eval": 6,
    "min_oos_snapshots_for_eval": 12,
}

SHORT_TERM_V40_BASELINE: dict[str, Any] = {
    "strategy_name": "短線波段 v4.0 (W2+M2)",
    "backtest_window": "2017-07 ~ 2026-12",
    "cagr_pct": 12.27,
    "cagr_ci95_pct": [0.93, 28.88],
    "mdd_pct": -34.98,
    "sharpe": 0.65,
    "profit_factor": 1.40,
    "expectancy_per_trade_pct": 1.26,
    "wf_oos_cagr_pct": 12.61,
    "wf_oos_mdd_pct": -24.85,
    "wf_oos_sharpe": 0.65,
    "expected_win_rate_pct": 52.0,
    "min_oos_trades_for_eval": 15,
}


def compute_params_fingerprint(params: dict[str, Any]) -> str:
    """對策略參數字典產生穩定 16 碼 SHA-256 指紋。"""
    canonical = json.dumps(params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


LONG_TERM_V45_FINGERPRINT = compute_params_fingerprint(LONG_TERM_V45_FROZEN_PARAMS)
SHORT_TERM_V40_FINGERPRINT = compute_params_fingerprint(SHORT_TERM_V40_FROZEN_PARAMS)


def extract_live_long_term_params() -> dict[str, Any]:
    """從現行長線主程式抽取實際執行參數。"""
    import free_tw_all_picker as lt

    return {
        "version": "4.5",
        "core_ratio": float(lt.CORE_RATIO),
        "sat_ratio": float(lt.SAT_RATIO),
        "top_n": int(lt.TOP_N),
        "rank_buffer_hold_n": int(lt.RANK_BUFFER_HOLD_N),
        "skip_recent_days": int(lt.SKIP_RECENT_DAYS),
        "trend_r2_subweight": float(lt.TREND_R2_SUBWEIGHT),
        "switch_hyst_pct": float(lt.SWITCH_HYST_PCT),
        "weight_mom": float(lt.WEIGHTS["mom"]),
        "weight_rev": float(lt.WEIGHTS["rev"]),
        "weight_trust": float(lt.WEIGHTS["trust"]),
        "max_bias_60": float(lt.MAX_BIAS_60),
        "max_pair_corr": float(lt.MAX_PAIR_CORR),
        "disaster_sl_pct": float(lt.DISASTER_SL_PCT),
    }


def extract_live_short_term_params() -> dict[str, Any]:
    """從現行短線掃描與出場監控程式抽取實際執行參數。"""
    import short_term_exit_monitor as stem
    import short_term_scanner as st

    return {
        "version": "4.0",
        "max_picks": int(st.MAX_PICKS),
        "rollover_rank_n": int(st.ROLLOVER_RANK_N),
        "close_sl_pct": float(st.CLOSE_SL_PCT),
        "tp_ref_pct": float(st.TP_REF_PCT),
        "trail_arm_pct": float(st.TRAIL_ARM_PCT),
        "trail_drop_pct": float(st.TRAIL_DROP_PCT),
        "hold_trading_days": int(st.HOLD_TRADING_DAYS),
        "max_short_corr": float(st.MAX_SHORT_CORR),
        "bear_0050_ma60_buf": float(stem.BEAR_0050_MA60_BUF),
        "defense_vol10_pct": float(st.DEFENSE_VOL10_PCT),
        "high_vol10_gate_pct": float(st.HIGH_VOL10_GATE_PCT),
    }


def _diff_params(expected: dict[str, Any], actual: dict[str, Any]) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    for key in sorted(set(expected) | set(actual)):
        if expected.get(key) != actual.get(key):
            diffs.append({"param": key, "frozen": expected.get(key), "live": actual.get(key)})
    return diffs


def audit_live_strategy_freeze() -> dict[str, Any]:
    """比對現行實盤參數與 2027+ 鎖定 OOS 規格是否一致，防止未紀錄之參數漂移。"""
    lt_live = extract_live_long_term_params()
    st_live = extract_live_short_term_params()
    lt_fp = compute_params_fingerprint(lt_live)
    st_fp = compute_params_fingerprint(st_live)
    lt_diffs = _diff_params(LONG_TERM_V45_FROZEN_PARAMS, lt_live)
    st_diffs = _diff_params(SHORT_TERM_V40_FROZEN_PARAMS, st_live)

    return {
        "oos_holdout_start": UNTOUCHED_OOS_START,
        "dev_sample_window": f"{DEV_SAMPLE_START} ~ {DEV_SAMPLE_END}",
        "all_frozen_intact": (not lt_diffs and not st_diffs),
        "long_term": {
            "frozen_fingerprint": LONG_TERM_V45_FINGERPRINT,
            "live_fingerprint": lt_fp,
            "intact": not lt_diffs,
            "diffs": lt_diffs,
        },
        "short_term": {
            "frozen_fingerprint": SHORT_TERM_V40_FINGERPRINT,
            "live_fingerprint": st_fp,
            "intact": not st_diffs,
            "diffs": st_diffs,
        },
    }
