"""台股長線雙引擎量化選股主程式（free_tw_all_picker.py｜v4.5 Skip-5 去過度擬合實證版）。

架構分工：
  - 資料抓取、重試、快取與健康度追蹤：core/data.py、core/health.py
  - 技術指標與買賣區間計算：core/indicators.py
  - 遲滯擇時、Skip-5 品質動能排序、續抱緩衝與再平衡：core/long_term_factors.py
  - HTML 週報渲染（含資料缺漏警示橫幅）：core/long_term_report.py

本檔保留核心策略常數與向後相容之公開函式介面，供既有工作流、短線模組、研究腳本與測試呼叫。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.config import (
    BASE_DIR,
    format_tw_price,
    now_tw,
    round_tw_tick,
)
from core.config import DEFAULT_HTTP_HEADERS as HEADERS
from core.config import load_dotenv_file as _core_load_dotenv_file
from core.config import roc_to_iso as _roc_to_iso_date
from core.data import (
    FINMIND_API_URL,
    audit_candidates_with_finmind,
    audit_short_term_chips_finmind,
    audit_single_stock_finmind,
    extract_ohlcv,
    fetch_exchange_alerts,
    fetch_finmind_dataset,
    fetch_issued_shares_table,
    fetch_json,
    fetch_ohlcv_batch,
    fetch_ohlcv_retry,
    fetch_tdcc_major_holders,
    fetch_tpex_multiday_chips,
    fetch_twse_latest_daily_quotes,
    fetch_twse_multiday_chips,
    fetch_upcoming_exdiv_30d,
    fetch_yahoo_chart_direct,
    find_col,
    find_col_optional,
    parse_par_value,
    sync_0050_with_finmind,
    to_num,
)
from core.data import load_market_data as _core_load_market_data
from core.health import get_health_tracker, load_workflow_step_warnings, reset_health_tracker
from core.indicators import (
    calc_suggested_buy_zone,
    calc_suggested_sell_zone,
    compute_atr14,
    compute_trend_r2_60,
)
from core.logging_utils import get_logger
from core.long_term_factors import build_portfolio_table as _core_build_portfolio_table
from core.long_term_factors import build_rebalance_action_plan as _core_build_rebalance_action_plan
from core.long_term_factors import (
    evaluate_regime_from_data,
    score_and_rank_satellites,
    select_satellites_with_buffer,
)
from core.long_term_report import render_long_term_html_report

logger = get_logger("free_tw_all_picker")

# ==========================================
# 1. 架構 1 核心參數設定（50% 0050 遲滯擇時 + 50% 龍頭動能營收 Top 4｜v4.5 Skip-5 去過度擬合實證版）
# ==========================================
TOTAL_BUDGET = 100000            # 總預算（新台幣 10 萬元）
CORE_RATIO = 0.50                # 核心部位：0050 擇時（50%）
SAT_RATIO = 0.50                 # 衛星部位：龍頭動能＋持續營收（50%）
TOP_N = 4                        # 滿倉期衛星最多持股檔數（半倉期自動縮為 Top 2）
RANK_BUFFER_HOLD_N = 10          # v4.4/v4.5：換股緩衝放寬至前 10 名續抱
SKIP_RECENT_DAYS = 5             # v4.5：動能計算剔除近 5 個交易日短線反轉噪音
TREND_R2_SUBWEIGHT = 0.25        # v4.3/v4.5：60 日趨勢平滑度 R² 佔動能子權重
SWITCH_HYST_PCT = 0.015          # v4.4/v4.5：0050 均線 ±1.5% 防洗盤遲滯帶
HISTORY_DIR = "history"          # 歷史選股快照資料夾
LONG_TERM_HOLDINGS_FILE = "long_term_holdings.csv"
REBALANCE_MIN_DELTA_TWD = 3000   # 續抱微調門檻（差額 < 3,000 元免動）

LEADER_POOL_SIZE = 180           # 真總市值龍頭池（上市櫃總市值前 180 大）
SHORTLIST_N = 90                 # 送入還原日 K 精算 20 日均量與 60/120 日動能之上限
MIN_DAY_VAL_PRE = 50_000_000     # 初篩單日最低成交金額：5,000 萬元
MIN_AVG_VAL_20 = 100_000_000     # 精篩近 20 日平均成交金額：1 億元
MAX_PE = 80.0                    # 容許高成長龍頭股之本益比上限
MAX_BIAS_60 = 0.35               # 避開末升段過熱：60 日乖離率上限 35%
MAX_PAIR_CORR = 0.75             # 族群分散：60 日日報酬相關係數上限
DISASTER_SL_PCT = 0.20           # 極端黑天鵝災難底線參考（非盤中緊停損）
TRUST_LOOKBACK_DAYS = 5          # 投信籌碼採近 5 個交易日累計
YF_MAX_WORKERS = 6               # Yahoo 報價併發抓取執行緒數

FINMIND_AUDIT_TOP_N = 20         # 僅對最終排名前 20 名執行 FinMind 體檢
MAX_MARGIN_CHG_10D = 60.0        # 無投信買超且近 10 日融資極端暴衝 > 60% 時剔除
MAX_MARGIN_USAGE_PCT = 60.0      # 無投信買超且融資使用率 > 60% 極度擁擠時剔除

WEIGHTS = {
    "mom": 0.60,                 # 品質動能（75% 60/120日複合漲幅 ＋ 25% 60日對數趨勢 R²）
    "rev": 0.40,                 # 持續營收成長（當月 YoY 60% + 累計 YoY 40%）
    "trust": 0.00,               # 投信近 5 日買超僅供報表參考與融資豁免
}

__all__ = [
    "BASE_DIR",
    "FINMIND_API_URL",
    "HEADERS",
    "TOTAL_BUDGET",
    "CORE_RATIO",
    "SAT_RATIO",
    "TOP_N",
    "RANK_BUFFER_HOLD_N",
    "SKIP_RECENT_DAYS",
    "TREND_R2_SUBWEIGHT",
    "SWITCH_HYST_PCT",
    "WEIGHTS",
    "load_dotenv_file",
    "fetch_json",
    "fetch_finmind_dataset",
    "to_num",
    "find_col",
    "find_col_optional",
    "parse_par_value",
    "extract_ohlcv",
    "fetch_yahoo_chart_direct",
    "fetch_ohlcv_retry",
    "fetch_ohlcv_batch",
    "sync_0050_with_finmind",
    "round_tw_tick",
    "format_tw_price",
    "compute_atr14",
    "compute_trend_r2_60",
    "calc_suggested_buy_zone",
    "calc_suggested_sell_zone",
    "fetch_issued_shares_table",
    "fetch_exchange_alerts",
    "fetch_twse_multiday_chips",
    "fetch_tpex_multiday_chips",
    "audit_single_stock_finmind",
    "audit_candidates_with_finmind",
    "fetch_tdcc_major_holders",
    "audit_short_term_chips_finmind",
    "_roc_to_iso_date",
    "fetch_twse_latest_daily_quotes",
    "fetch_upcoming_exdiv_30d",
    "load_market_data",
    "evaluate_market_regime",
    "load_long_term_holdings",
    "load_previous_satellite_holdings",
    "select_satellite_stocks",
    "build_rebalance_action_plan",
    "build_portfolio_table",
    "render_html_report",
    "run_picker",
]


def load_dotenv_file(env_path: Path | None = None) -> None:
    """輕量載入專案根目錄 .env 檔案（委派 core.config）。"""
    _core_load_dotenv_file(env_path or (BASE_DIR / ".env"))


def load_market_data() -> dict[str, Any]:
    """整合上市與上櫃全市場價量、真總市值、估值、營收、近 5 日投信籌碼與官方警示。"""
    return _core_load_market_data(trust_lookback_days=TRUST_LOOKBACK_DAYS)


def evaluate_market_regime(market_info: dict[str, Any]) -> dict[str, Any]:
    """嚴格依 0050.TW 還原價（自動以 FinMind 補齊最新日）判定主控倉位，並彙整總經參考卡。"""
    logger.info("3/5 計算 0050 季線/半年線/月線主控開關（含 FinMind 最新日補齊）與國際總經參考指標...")
    df0050 = fetch_ohlcv_retry("0050.TW", period="1y")
    df0050, source_0050 = sync_0050_with_finmind(df0050)
    macro_map = fetch_ohlcv_batch(["TWD=X", "^SOX", "TSM", "^VIX", "^TNX"], period="6mo", max_workers=5)
    return evaluate_regime_from_data(
        df0050,
        source_0050,
        market_info,
        macro_map,
        switch_hyst_pct=SWITCH_HYST_PCT,
        top_n=TOP_N,
    )


def load_long_term_holdings(holdings_file: str = LONG_TERM_HOLDINGS_FILE) -> pd.DataFrame:
    """讀取真實長線持股紀錄檔 long_term_holdings.csv。"""
    p = BASE_DIR / holdings_file
    cols = ["代號", "市場", "名稱", "類型", "股數", "買進均價", "進場日", "備註"]
    if not p.exists():
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_csv(p, dtype={"代號": str})
        if df.empty:
            return pd.DataFrame(columns=cols)
        df["代號"] = df["代號"].astype(str).str.strip()
        df["股數"] = pd.to_numeric(df["股數"], errors="coerce").fillna(0.0)
        df["買進均價"] = pd.to_numeric(df["買進均價"], errors="coerce").fillna(0.0)
        return df[(df["代號"] != "") & (df["代號"].str.lower() != "nan") & (df["股數"] > 0)].copy()
    except Exception as exc:  # noqa: BLE001
        logger.warning("讀取 %s 失敗：%s", holdings_file, exc)
        return pd.DataFrame(columns=cols)


def load_previous_satellite_holdings(
    history_dir: str = HISTORY_DIR,
    real_holdings: pd.DataFrame | None = None,
) -> tuple[set[str], str | None]:
    """優先使用 long_term_holdings.csv 真實衛星庫存（排除 ETF）；若為空則退回 history/ 最新非今日快照。"""
    if real_holdings is not None and not real_holdings.empty:
        real_sats = {
            str(r["代號"]).strip()
            for _, r in real_holdings.iterrows()
            if str(r["代號"]).strip() not in ("0050", "TWD", "")
            and str(r.get("市場", "")).strip().upper() != "ETF"
            and str(r.get("類型", "")).strip() not in ("核心", "自選ETF", "ETF")
        }
        if real_sats:
            return real_sats, f"{LONG_TERM_HOLDINGS_FILE}(真實庫存)"

    h_path = BASE_DIR / history_dir
    if not h_path.exists():
        return set(), None
    today_str = now_tw().strftime("%Y-%m-%d")

    candidates: list[tuple[str, Path]] = []
    for p in sorted(h_path.glob("picks_*.csv")):
        m = re.search(r"picks_(\d{4}-\d{2}-\d{2})\.csv$", p.name)
        if not m:
            continue
        dt_str = m.group(1)
        if dt_str < today_str:
            candidates.append((dt_str, p))

    if not candidates:
        return set(), None

    latest_dt, latest_file = candidates[-1]
    try:
        df_prev = pd.read_csv(latest_file, dtype={"代號": str})
        held: set[str] = set()
        for _, r in df_prev.iterrows():
            code = str(r.get("代號", "")).strip()
            role = str(r.get("部位角色", "")).strip()
            shares = float(pd.to_numeric(r.get("建議零股股數", 0), errors="coerce") or 0.0)
            if code not in ("0050", "TWD", "") and not role.startswith("觀察") and shares > 0:
                held.add(code)
        return held, latest_dt
    except Exception as exc:  # noqa: BLE001
        logger.warning("讀取歷史快照 %s 失敗：%s", latest_file.name, exc)
        return set(), None


def select_satellite_stocks(
    all_stocks: pd.DataFrame,
    regime: dict[str, Any],
    chip_days_count: int,
    prev_sat_codes: set[str] | None = None,
) -> tuple[pd.DataFrame, str]:
    """執行三階段龍頭動能篩選，並於空手模式下自動轉為觀察名單。"""
    pos_scale = float(regime["pos_scale"])
    target_sat_n = int(regime["target_sat_n"])
    watch_only = pos_scale == 0.0
    watch_target_n = TOP_N if watch_only else target_sat_n

    if watch_only:
        logger.info("4/5 大盤主開關為「0%% 空手避險」，改以觀察名單模式挑選最強真龍頭 Top %d...", TOP_N)

    has_mcap = all_stocks["MarketCapBillion"].notna().sum() >= LEADER_POOL_SIZE
    if has_mcap:
        leaders = all_stocks.sort_values("MarketCapBillion", ascending=False).head(LEADER_POOL_SIZE).copy()
        pool_label = f"真總市值前 {LEADER_POOL_SIZE} 大"
    else:
        leaders = all_stocks.sort_values("TradeValue", ascending=False).head(LEADER_POOL_SIZE).copy()
        pool_label = f"成交金額前 {LEADER_POOL_SIZE} 大（市值備援）"

    pre_filtered = leaders[
        (leaders["TradeValue"] >= MIN_DAY_VAL_PRE)
        & (leaders["Close"] >= 15) & (leaders["Close"] <= 2000)
        & (leaders["PEratio"] > 0) & (leaders["PEratio"] < MAX_PE)
        & (leaders["RevYoY"] > 0)
        & (leaders["RevSustained"] > 0)
    ].copy()

    if len(pre_filtered) < 12:
        pre_filtered = leaders[
            (leaders["TradeValue"] >= MIN_DAY_VAL_PRE)
            & (leaders["Close"] >= 15) & (leaders["Close"] <= 2000)
            & (leaders["PEratio"] > 0) & (leaders["PEratio"] < MAX_PE)
            & (leaders["RevYoY"] > 0)
        ].copy()

    shortlist = pre_filtered.sort_values("TradeValue", ascending=False).head(SHORTLIST_N).copy()
    logger.info("4/5 %s初篩出 %d 檔，精算 20日均量、Skip-5 動能與處置股過濾...", pool_label, len(shortlist))

    if shortlist.empty:
        return pd.DataFrame(), f"第一階段（{pool_label}）無符合條件之標的，本期衛星部位維持現金觀望。"

    ticker_map = {str(row["Code"]): f"{row['Code']}{row['Suffix']}" for _, row in shortlist.iterrows()}
    ohlcv_map = fetch_ohlcv_batch(list(ticker_map.values()), period="1y", max_workers=YF_MAX_WORKERS)

    ranked, returns_map, excluded_punish = score_and_rank_satellites(
        shortlist,
        ohlcv_map,
        ticker_map,
        chip_days_count,
        skip_recent_days=SKIP_RECENT_DAYS,
        min_avg_val_20=MIN_AVG_VAL_20,
        max_bias_60=MAX_BIAS_60,
        trend_r2_subweight=TREND_R2_SUBWEIGHT,
        weights=WEIGHTS,
    )
    if ranked.empty:
        return pd.DataFrame(), "本期無任何非處置龍頭股同時通過「20日均量>=1億、站上月季線、60日乖離<=35%」濾網，維持現金觀望。"

    audit_codes = ranked["Code"].head(FINMIND_AUDIT_TOP_N).tolist()
    logger.info("4/5 透過 FinMind 對前 %d 檔高分候選龍頭執行季報獲利、現金流與融資過熱體檢...", len(audit_codes))
    fm_df = audit_candidates_with_finmind(audit_codes)
    ranked = ranked.merge(fm_df, on="Code", how="left")

    sat_picks, sel_stats = select_satellites_with_buffer(
        ranked,
        returns_map,
        watch_target_n=watch_target_n,
        watch_only=watch_only,
        prev_sat_codes=prev_sat_codes,
        rank_buffer_hold_n=RANK_BUFFER_HOLD_N,
        max_pair_corr=MAX_PAIR_CORR,
        max_margin_chg_10d=MAX_MARGIN_CHG_10D,
        max_margin_usage_pct=MAX_MARGIN_USAGE_PCT,
    )
    if sat_picks.empty:
        return pd.DataFrame(), "通過技術濾網之龍頭股未通過 FinMind 獲利品質與融資過熱體檢，本期維持現金觀望。"

    kept_by_buffer = sel_stats["kept_by_buffer"]
    buffer_msg = f"、前 {RANK_BUFFER_HOLD_N} 緩衝續抱 {kept_by_buffer} 檔" if kept_by_buffer > 0 else ""
    filter_stats = (
        f"自{pool_label}精篩 {len(ranked)} 檔（剔除處置 {excluded_punish} 檔）"
        f"，經 FinMind 體檢（淘汰本業虧損 {sel_stats['skipped_quality']} 檔、極端融資 {sel_stats['skipped_margin']} 檔）"
        f"與相關性去重（上限 {MAX_PAIR_CORR:.2f}，跳過 {sel_stats['skipped_corr']} 檔{buffer_msg}）"
    )
    if watch_only:
        note = (
            f"【空手避險｜僅供觀察】{filter_stats}後選出目前最強真龍頭 Top {len(sat_picks)}；"
            f"紀律維持 0% 空手留現金，待 0050 有效站回月線或半年線（+{SWITCH_HYST_PCT * 100:.1f}% 遲滯門檻）後再進場。"
        )
    else:
        note = f"{filter_stats}後入選 {len(sat_picks)} / {target_sat_n} 檔（寧缺勿濫，缺額自動保留為現金）。"
    return sat_picks, note


def build_portfolio_table(
    regime: dict[str, Any],
    sat_picks: pd.DataFrame,
    exdiv_map: dict[str, str] | None = None,
    tdcc_map: dict[str, dict[str, float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """組裝完整零股配置清單（委派 core.long_term_factors）。"""
    return _core_build_portfolio_table(
        regime,
        sat_picks,
        total_budget=TOTAL_BUDGET,
        core_ratio=CORE_RATIO,
        sat_ratio=SAT_RATIO,
        top_n=TOP_N,
        disaster_sl_pct=DISASTER_SL_PCT,
        exdiv_map=exdiv_map,
        tdcc_map=tdcc_map,
    )


def build_rebalance_action_plan(
    real_holdings: pd.DataFrame,
    display_df: pd.DataFrame,
    market_info: dict[str, Any],
    regime: dict[str, Any],
    exdiv_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """比對真實長線持股與本期目標配置（委派 core.long_term_factors）。"""
    def _fallback_px(ticker: str) -> float:
        df_fb = fetch_ohlcv_retry(ticker, period="1mo")
        return float(df_fb["Close"].iloc[-1]) if (df_fb is not None and not df_fb.empty) else float(np.nan)

    return _core_build_rebalance_action_plan(
        real_holdings,
        display_df,
        market_info,
        regime,
        exdiv_map=exdiv_map,
        disaster_sl_pct=DISASTER_SL_PCT,
        rebalance_min_delta_twd=REBALANCE_MIN_DELTA_TWD,
        fallback_price_fetcher=_fallback_px,
    )


def render_html_report(
    display_df: pd.DataFrame,
    regime: dict[str, Any],
    market_info: dict[str, Any],
    sat_filter_note: str,
    stats: dict[str, Any],
    ai_brief_html: str | None = None,
    rebalance_plan: dict[str, Any] | None = None,
    health_issues: list[Any] | None = None,
) -> str:
    """渲染長線雙引擎 HTML 週報 v4.5（含資料健康度警示橫幅）。"""
    issues = health_issues if health_issues is not None else get_health_tracker().issues()
    return render_long_term_html_report(
        display_df=display_df,
        regime=regime,
        market_info=market_info,
        sat_filter_note=sat_filter_note,
        stats=stats,
        total_budget=TOTAL_BUDGET,
        top_n=TOP_N,
        leader_pool_size=LEADER_POOL_SIZE,
        rank_buffer_hold_n=RANK_BUFFER_HOLD_N,
        switch_hyst_pct=SWITCH_HYST_PCT,
        rebalance_min_delta_twd=REBALANCE_MIN_DELTA_TWD,
        long_term_holdings_file=LONG_TERM_HOLDINGS_FILE,
        ai_brief_html=ai_brief_html,
        rebalance_plan=rebalance_plan,
        health_issues=issues,
    )


def run_picker(output_dir: str = ".", ai_brief_html: str | None = None) -> dict[str, Any]:
    """執行完整 v4.5 雙引擎選股流程，匯出 CSV、HTML 週報與結構化 JSON 摘要。"""
    load_dotenv_file()
    tracker = reset_health_tracker()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    load_workflow_step_warnings(out_path, tracker=tracker)

    market_info = load_market_data()
    regime = evaluate_market_regime(market_info)
    real_holdings = load_long_term_holdings(LONG_TERM_HOLDINGS_FILE)
    prev_sat_codes, prev_snap_dt = load_previous_satellite_holdings(HISTORY_DIR, real_holdings=real_holdings)
    sat_picks, sat_filter_note = select_satellite_stocks(
        market_info["all_stocks"],
        regime,
        market_info["chip_days_count"],
        prev_sat_codes=prev_sat_codes,
    )
    exdiv_map = fetch_upcoming_exdiv_30d(days_ahead=30)
    tdcc_map, tdcc_date = fetch_tdcc_major_holders()
    display_df, stats = build_portfolio_table(regime, sat_picks, exdiv_map=exdiv_map, tdcc_map=tdcc_map)
    rebalance_plan = build_rebalance_action_plan(real_holdings, display_df, market_info, regime, exdiv_map=exdiv_map)

    print(f"\n5/5 === v4.5 架構 1（50% 0050 ±1.5%遲滯擇時 + 50% Skip-5動能60%/營收40% 龍頭 + 緩衝 Top {RANK_BUFFER_HOLD_N}）最終配置清單 ===")
    print(f"主開關狀態：{regime['switch_title']}")
    print(
        f"資料狀態：TWSE 籌碼 {market_info['latest_twse_date']}（{market_info['chip_days_count']} 日累計）｜"
        f"0050 報價 {regime['yf_latest_date']}（{regime['source_0050']}）"
    )
    print(f"實際建議投入：{stats['total_invested']:,} 元（{stats['actual_invest_pct']}%）｜保留現金：{stats['cash_reserve']:,} 元")
    print(display_df.to_string(index=False))

    csv_path = out_path / "tw_all_free_picks.csv"
    html_path = out_path / "report.html"
    json_path = out_path / "picks_summary.json"

    display_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    health_summary = tracker.summary_dict()
    html_content = render_html_report(
        display_df=display_df,
        regime=regime,
        market_info=market_info,
        sat_filter_note=sat_filter_note,
        stats=stats,
        ai_brief_html=ai_brief_html,
        rebalance_plan=rebalance_plan,
        health_issues=tracker.issues(),
    )
    html_path.write_text(html_content, encoding="utf-8")

    current_tw = now_tw()
    summary_payload = {
        "version": "4.5",
        "generated_at_tw": current_tw.strftime("%Y-%m-%d %H:%M:%S"),
        "is_rebalance_week": 14 <= current_tw.day <= 20,
        "prev_snapshot_date": prev_snap_dt,
        "prev_satellite_holdings": sorted(prev_sat_codes),
        "data_health": health_summary,
        "data_dates": {
            "twse_chips": market_info["latest_twse_date"],
            "chip_lookback_days": market_info["chip_days_count"],
            "yfinance_0050": regime["yf_latest_date"],
            "source_0050": regime["source_0050"],
            "tpex_status": market_info["tpex_status"],
            "tdcc_holders": tdcc_date or "未取得",
        },
        "regime": {
            "pos_scale": regime["pos_scale"],
            "switch_title": regime["switch_title"],
            "switch_reason": regime["switch_reason"],
            "switch_action": regime["switch_action"],
            "p0": round(regime["p0"], 2),
            "ma20_0": round(regime["ma20_0"], 2),
            "ma60_0": round(regime["ma60_0"], 2),
            "ma120_0": round(regime["ma120_0"], 2),
            "bias60_pct": round(regime["bias60_0"], 2),
        },
        "macro_cards": regime["macro_cards"],
        "ref_notes": regime["ref_notes"],
        "sat_filter_note": sat_filter_note,
        "stats": stats,
        "rebalance_plan": {
            "has_holdings": rebalance_plan["has_holdings"],
            "total_cost": rebalance_plan["total_cost"],
            "total_value": rebalance_plan["total_value"],
            "total_pnl": rebalance_plan["total_pnl"],
            "total_ret_pct": rebalance_plan["total_ret_pct"],
            "rows": [{k: v for k, v in rr.items() if not k.startswith("_")} for rr in rebalance_plan["rows"]],
        },
        "portfolio": display_df.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已成功匯出 {csv_path}、{html_path} 與 {json_path}")
    return summary_payload


if __name__ == "__main__":
    run_picker()
