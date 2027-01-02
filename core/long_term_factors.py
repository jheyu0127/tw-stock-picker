"""長線雙引擎量化因子計算、遲滯擇時與投組組裝（core/long_term_factors.py｜v4.5）。

所有函式均為純邏輯或接受資料注入，不直接執行外部網路請求，便於以固定假價格資料撰寫決定性單元與快照測試。
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from core.indicators import (
    calc_suggested_buy_zone,
    calc_suggested_sell_zone,
    compute_atr14,
    compute_skip_momentum,
    compute_trend_r2_60,
)
from core.logging_utils import get_logger

logger = get_logger("core.long_term_factors")


def step_hysteresis_scale(
    px_v: float,
    m20_v: float,
    m60_v: float,
    m120_v: float,
    prev_s: float | None,
    switch_hyst_pct: float = 0.015,
) -> float:
    """單步 0050 ±1.5% 遲滯緩衝帶倉位狀態機（0.0 / 0.5 / 1.0）。"""
    if switch_hyst_pct <= 0.0 or prev_s is None:
        if px_v >= m60_v:
            return 1.0
        if (px_v >= m120_v) or (px_v >= m20_v):
            return 0.5
        return 0.0
    up, dn = 1.0 + switch_hyst_pct, 1.0 - switch_hyst_pct
    if prev_s == 1.0:
        if px_v >= m60_v * dn:
            return 1.0
        if (px_v >= m120_v * dn) or (px_v >= m20_v * dn):
            return 0.5
        return 0.0
    if prev_s == 0.5:
        if px_v >= m60_v * up:
            return 1.0
        if (px_v >= m120_v * dn) or (px_v >= m20_v * dn):
            return 0.5
        return 0.0
    if px_v >= m60_v * up:
        return 1.0
    if (px_v >= m120_v * up) or (px_v >= m20_v * up):
        return 0.5
    return 0.0


def evaluate_regime_from_data(
    df0050: pd.DataFrame,
    source_0050: str,
    market_info: dict[str, Any],
    macro_map: dict[str, pd.DataFrame],
    *,
    switch_hyst_pct: float = 0.015,
    top_n: int = 4,
) -> dict[str, Any]:
    """依據 0050 日 K、市場寬度與總經資料計算主控開關與總經儀表板（純函式）。"""
    c0050 = df0050["Close"] if not df0050.empty else pd.Series(dtype=float)
    if len(c0050) < 121:
        raise RuntimeError(f"0050.TW 歷史資料不足（僅取得 {len(c0050)} 筆），無法計算 120 日半年線與動能。")

    yf_latest_dt = pd.to_datetime(c0050.index[-1])
    yf_latest_date = yf_latest_dt.strftime("%Y-%m-%d")

    p0 = float(c0050.iloc[-1])
    ma5_0 = float(c0050.tail(5).mean())
    ma10_0 = float(c0050.tail(10).mean())
    ma20_0 = float(c0050.tail(20).mean())
    ma60_0 = float(c0050.tail(60).mean())
    ma120_0 = float(c0050.tail(120).mean())
    atr14_0 = compute_atr14(df0050)
    buy_zone_0050 = calc_suggested_buy_zone(p0, ma5_0, ma10_0, ma20_0, ma60_0, atr14_0, is_etf=True)
    mom60_0050 = (p0 / float(c0050.iloc[-61]) - 1.0) * 100.0
    mom120_0050 = (p0 / float(c0050.iloc[-121]) - 1.0) * 100.0
    bias60_0 = (p0 / ma60_0 - 1.0) * 100.0

    ma20_s = c0050.rolling(20).mean()
    ma60_s = c0050.rolling(60).mean()
    ma120_s = c0050.rolling(120).mean()
    dates_0 = c0050.index

    running_scale: float | None = None
    seen_ym: set[tuple[int, int]] = set()
    for i in range(120, len(c0050)):
        dt_i = dates_0[i]
        ym = (dt_i.year, dt_i.month)
        is_m = dt_i.day >= 15 and ym not in seen_ym
        if is_m:
            seen_ym.add(ym)
        is_w = (i == len(c0050) - 1) or (dates_0[i + 1].isocalendar().week != dt_i.isocalendar().week)
        if is_m or is_w or running_scale is None:
            running_scale = step_hysteresis_scale(
                float(c0050.iloc[i]),
                float(ma20_s.iloc[i]),
                float(ma60_s.iloc[i]),
                float(ma120_s.iloc[i]),
                running_scale,
                switch_hyst_pct=switch_hyst_pct,
            )
    pos_scale = float(running_scale if running_scale is not None else 0.0)
    hyst_tag = f"（含 ±{switch_hyst_pct * 100:.1f}% 防洗盤遲滯帶）" if switch_hyst_pct > 0 else ""

    if pos_scale == 1.00:
        target_sat_n = top_n
        switch_title = "🟢 滿倉多頭模式（總倉位 100%）"
        switch_color = "#dc2626"
        switch_reason = f"0050 收盤 {p0:.2f} 穩守季線 {ma60_0:.2f} 多頭區{hyst_tag}（乖離 {bias60_0:+.1f}%），雙引擎全速運作。"
        switch_action = f"核心 0050 配置 50%（50,000 元）＋ 衛星龍頭最多 Top {top_n} 配置 50%（每檔 12,500 元）。"
    elif pos_scale == 0.50:
        target_sat_n = max(1, top_n // 2)
        switch_title = "🟡 半倉警戒模式（總倉位 50%）"
        switch_color = "#d97706"
        if p0 >= ma120_0 * (1.0 - switch_hyst_pct):
            switch_reason = f"0050 收盤 {p0:.2f} 低於季線升倉門檻，但仍守穩半年線 {ma120_0:.2f} 防守區{hyst_tag}。"
        else:
            switch_reason = f"0050 收盤 {p0:.2f} 處於月線 {ma20_0:.2f} 反彈觀察區{hyst_tag}。"
        switch_action = f"核心 0050 降至 25%（25,000 元）＋ 衛星縮減為最多 Top {target_sat_n}（每檔 12,500 元），保留 50% 現金。"
    else:
        target_sat_n = 0
        switch_title = "🔴 空手避險模式（總倉位 0%，附觀察名單）"
        switch_color = "#16a34a"
        reentry_20 = ma20_0 * (1.0 + switch_hyst_pct)
        switch_reason = f"0050 收盤 {p0:.2f} 低於半年線 {ma120_0:.2f} 與月線有效站回門檻 {reentry_20:.2f}{hyst_tag}，維持長空頭防禦機制。"
        switch_action = f"資金紀律維持 0% 投入（保留 100,000 元現金）；下方另列目前最強勢龍頭 Top {top_n} 作為觀察名單（建議股數為 0）。"

    ref_notes: list[str] = []
    twse_date = str(market_info.get("latest_twse_date", "未知"))
    if twse_date != "未知":
        lag_days = abs((pd.to_datetime(twse_date) - yf_latest_dt).days)
        if lag_days > 2:
            ref_notes.append(
                f"⚠️ 資料日期提醒：TWSE 籌碼日（{twse_date}）與 0050 報價日（{yf_latest_date}）相差 {lag_days} 天，請確認報價是否尚未更新。"
            )

    adv_count = int(market_info.get("adv_count", 0))
    dec_count = int(market_info.get("dec_count", 0))
    adv_ratio = float(market_info.get("adv_ratio", 0.5))

    if adv_ratio >= 0.55:
        br_title, br_color = "🟢 全面偏多", "#dc2626"
    elif adv_ratio >= 0.45:
        br_title, br_color = "🟡 族群輪動", "#d97706"
    else:
        br_title, br_color = "🔴 結構偏弱", "#16a34a"
    br_detail = f"上漲 {adv_count} / 下跌 {dec_count}（{adv_ratio * 100:.1f}%）"
    if p0 >= ma20_0 and adv_ratio < 0.40:
        ref_notes.append("⚠️ 市場寬度提醒：0050 站上月線但全市場逾六成個股收黑，呈現「拉積盤」結構，衛星個股切勿過度追價。")

    fx_title, fx_detail, fx_color = "無法取得", "—", "#64748b"
    c_fx = macro_map["TWD=X"]["Close"] if "TWD=X" in macro_map else pd.Series(dtype=float)
    if len(c_fx) >= 20:
        p_fx, m20_fx = float(c_fx.iloc[-1]), float(c_fx.tail(20).mean())
        fx_bias = (p_fx / m20_fx - 1.0) * 100.0
        if p_fx <= m20_fx:
            fx_title, fx_color = "🟢 台幣偏升（匯入）", "#dc2626"
        elif p_fx <= m20_fx * 1.008:
            fx_title, fx_color = "🟡 匯率持平", "#d97706"
        else:
            fx_title, fx_color = "🔴 台幣偏貶（匯出）", "#16a34a"
            ref_notes.append("⚠️ 匯率提醒：台幣弱於月均線，留意潛在外資提款權值股之短線波動。")
        fx_detail = f"{p_fx:.2f}（相對月均 {fx_bias:+.2f}%）"

    us_title, us_detail, us_color = "無法取得", "—", "#64748b"
    c_sox = macro_map["^SOX"]["Close"] if "^SOX" in macro_map else pd.Series(dtype=float)
    c_tsm = macro_map["TSM"]["Close"] if "TSM" in macro_map else pd.Series(dtype=float)
    us_parts: list[str] = []
    us_pts = 0
    if len(c_sox) >= 60:
        ps, ms60 = float(c_sox.iloc[-1]), float(c_sox.tail(60).mean())
        us_pts += 1 if ps >= ms60 else 0
        us_parts.append(f"費半 {ps:,.0f} ({(ps / ms60 - 1) * 100:+.1f}%)")
    if len(c_tsm) >= 60:
        pt, mt60 = float(c_tsm.iloc[-1]), float(c_tsm.tail(60).mean())
        us_pts += 1 if pt >= mt60 else 0
        us_parts.append(f"TSM {pt:.1f} ({(pt / mt60 - 1) * 100:+.1f}%)")
    if us_parts:
        us_detail = "｜".join(us_parts)
        if us_pts == 2:
            us_title, us_color = "🟢 半導體雙多", "#dc2626"
        elif us_pts == 1:
            us_title, us_color = "🟡 科技分歧", "#d97706"
        else:
            us_title, us_color = "🔴 半導體轉弱", "#16a34a"
            ref_notes.append("⚠️ 美股科技提醒：費半與台積電 ADR 均低於季線，電子權值開盤震盪機率升高。")

    risk_title, risk_detail, risk_color = "無法取得", "—", "#64748b"
    c_vix = macro_map["^VIX"]["Close"] if "^VIX" in macro_map else pd.Series(dtype=float)
    c_tnx = macro_map["^TNX"]["Close"] if "^TNX" in macro_map else pd.Series(dtype=float)
    r_parts: list[str] = []
    vix_val = np.nan
    if len(c_vix) >= 2:
        vix_val = float(c_vix.iloc[-1])
        r_parts.append(f"VIX {vix_val:.1f}")
    if len(c_tnx) >= 20:
        ptnx = float(c_tnx.iloc[-1])
        r_parts.append(f"美債10Y {ptnx:.2f}%")
    if r_parts:
        risk_detail = "｜".join(r_parts)
        if not np.isnan(vix_val) and vix_val < 20:
            risk_title, risk_color = "🟢 情緒平穩", "#0f766e"
        elif not np.isnan(vix_val) and vix_val <= 28:
            risk_title, risk_color = "🟡 波動升溫", "#d97706"
        else:
            risk_title, risk_color = "🔴 高度恐慌", "#dc2626"
            ref_notes.append("⚠️ 恐慌指標提醒：VIX 處於高位，建議週一開盤後分批掛零股、避開早盤劇烈跳空。")

    if not ref_notes:
        ref_notes.append("✅ 外部總經與內部寬度皆無明顯異常背離，依 0050 主開關與月頻紀律執行即可。")

    return {
        "p0": p0,
        "ma5_0": ma5_0,
        "ma10_0": ma10_0,
        "ma20_0": ma20_0,
        "ma60_0": ma60_0,
        "ma120_0": ma120_0,
        "atr14_0": atr14_0,
        "buy_zone_0050": buy_zone_0050,
        "mom60_0050": mom60_0050,
        "mom120_0050": mom120_0050,
        "bias60_0": bias60_0,
        "pos_scale": pos_scale,
        "target_sat_n": target_sat_n,
        "switch_title": switch_title,
        "switch_color": switch_color,
        "switch_reason": switch_reason,
        "switch_action": switch_action,
        "yf_latest_date": yf_latest_date,
        "source_0050": source_0050,
        "ref_notes": ref_notes,
        "macro_cards": {
            "breadth": {"title": br_title, "detail": br_detail, "color": br_color},
            "fx": {"title": fx_title, "detail": fx_detail, "color": fx_color},
            "us_tech": {"title": us_title, "detail": us_detail, "color": us_color},
            "risk": {"title": risk_title, "detail": risk_detail, "color": risk_color},
        },
    }


def compute_satellite_metrics(
    code: str,
    ohlcv: pd.DataFrame | None,
    fallback_trade_value: float,
    *,
    skip_recent_days: int = 5,
) -> tuple[dict[str, Any] | None, pd.Series | None]:
    """計算單一衛星候選股之均線、ATR14、Skip-5 動能、60 日趨勢 R² 與乖離率。"""
    if ohlcv is None or ohlcv.empty or len(ohlcv) < 125:
        return None, None
    c = ohlcv["Close"]
    v = ohlcv["Volume"]
    last_c = float(c.iloc[-1])
    ma5 = float(c.tail(5).mean())
    ma10 = float(c.tail(10).mean())
    ma20 = float(c.tail(20).mean())
    ma60 = float(c.tail(60).mean())
    atr14 = compute_atr14(ohlcv)

    vol_med = float(v.tail(20).median())
    avg_val_20 = float((c * v).tail(20).mean()) if vol_med > 0 else float(fallback_trade_value)

    mom60, mom120 = compute_skip_momentum(c, skip_days=skip_recent_days)
    comp_mom = 0.50 * mom60 + 0.50 * mom120
    trend_r2_60 = compute_trend_r2_60(c)
    bias20 = last_c / ma20 - 1.0
    bias60 = last_c / ma60 - 1.0
    ret60 = c.pct_change().dropna().tail(60)

    metrics = {
        "Code": code,
        "AvgVal20": avg_val_20,
        "MA5": ma5,
        "MA10": ma10,
        "MA20": ma20,
        "MA60": ma60,
        "ATR14": atr14,
        "Mom60": mom60,
        "Mom120": mom120,
        "CompMom": comp_mom,
        "TrendR2_60": trend_r2_60,
        "Bias20": bias20,
        "Bias60": bias60,
        "AboveMA20": last_c > ma20,
        "AboveMA60": last_c > ma60,
    }
    return metrics, ret60


def score_and_rank_satellites(
    shortlist: pd.DataFrame,
    ohlcv_map: dict[str, pd.DataFrame],
    ticker_map: dict[str, str],
    chip_days_count: int,
    *,
    skip_recent_days: int = 5,
    min_avg_val_20: float = 100_000_000.0,
    max_bias_60: float = 0.35,
    trend_r2_subweight: float = 0.25,
    weights: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.Series], int]:
    """對初篩龍頭池計算技術指標、套用第二階段濾網並依雙主力因子評分排序。"""
    w = weights or {"mom": 0.60, "rev": 0.40, "trust": 0.00}
    records: list[dict[str, Any]] = []
    returns_map: dict[str, pd.Series] = {}

    for _, row in shortlist.iterrows():
        code = str(row["Code"])
        ticker = ticker_map[code]
        ohlcv = ohlcv_map.get(ticker)
        try:
            metrics, ret60 = compute_satellite_metrics(
                code,
                ohlcv,
                float(row["TradeValue"]),
                skip_recent_days=skip_recent_days,
            )
            if metrics is not None and ret60 is not None:
                records.append(metrics)
                returns_map[code] = ret60
        except Exception as exc:  # noqa: BLE001
            logger.warning("計算衛星候選股 %s 技術指標失敗：%s", code, exc)
            continue

    if not records:
        return pd.DataFrame(), returns_map, 0

    tech_df = pd.DataFrame(records)
    merged = shortlist.merge(tech_df, on="Code", how="inner")

    before_punish = merged[
        (merged["AvgVal20"] >= min_avg_val_20)
        & (merged["AboveMA60"])
        & (merged["AboveMA20"])
        & (merged["Bias60"] <= max_bias_60)
    ].copy()

    excluded_punish = int(before_punish["IsPunish"].sum())
    strict_pool = before_punish[~before_punish["IsPunish"]].copy()
    if strict_pool.empty:
        return pd.DataFrame(), returns_map, excluded_punish

    denom_val = strict_pool["AvgVal20"] * max(1, chip_days_count) + 1.0
    strict_pool["TrustValRatio5D"] = (strict_pool["TrustNet5D"] * strict_pool["Close"]) / denom_val

    strict_pool["r_mom_raw"] = strict_pool["CompMom"].rank(pct=True)
    strict_pool["r_r2"] = strict_pool["TrendR2_60"].rank(pct=True)
    strict_pool["r_mom"] = (1.0 - trend_r2_subweight) * strict_pool["r_mom_raw"] + trend_r2_subweight * strict_pool["r_r2"]
    strict_pool["r_rev"] = strict_pool["RevSustained"].rank(pct=True)
    strict_pool["r_trust"] = strict_pool["TrustValRatio5D"].rank(pct=True)
    strict_pool["FinalScore"] = (
        w["mom"] * strict_pool["r_mom"]
        + w["rev"] * strict_pool["r_rev"]
        + w["trust"] * strict_pool["r_trust"]
    )
    ranked = strict_pool.sort_values("FinalScore", ascending=False).reset_index(drop=True)
    return ranked, returns_map, excluded_punish


def select_satellites_with_buffer(
    ranked: pd.DataFrame,
    returns_map: dict[str, pd.Series],
    *,
    watch_target_n: int,
    watch_only: bool,
    prev_sat_codes: set[str] | None = None,
    rank_buffer_hold_n: int = 10,
    max_pair_corr: float = 0.75,
    max_margin_chg_10d: float = 60.0,
    max_margin_usage_pct: float = 60.0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """套用 FinMind 品質／極端融資濾網、Top-10 續抱緩衝與相關性去重，回傳入選衛星股與統計。"""
    qualified_indices: list[int] = []
    skipped_quality = 0
    skipped_margin = 0

    for idx, r in ranked.iterrows():
        eps_val = r.get("EPSLatest", np.nan)
        opm_val = r.get("OpMarginPct", np.nan)
        if (pd.notna(eps_val) and float(eps_val) <= 0.0) or (pd.notna(opm_val) and float(opm_val) <= 0.0):
            skipped_quality += 1
            continue

        trust_5d = float(r.get("TrustNet5D", 0.0))
        mg_chg = r.get("MarginChg10DPct", np.nan)
        mg_use = r.get("MarginUsagePct", np.nan)
        if trust_5d <= 0.0:
            if pd.notna(mg_chg) and float(mg_chg) > max_margin_chg_10d:
                skipped_margin += 1
                continue
            if pd.notna(mg_use) and pd.notna(mg_chg) and float(mg_use) > max_margin_usage_pct and float(mg_chg) > 0.0:
                skipped_margin += 1
                continue

        qualified_indices.append(int(idx))

    qualified = ranked.loc[qualified_indices].copy().reset_index(drop=True)
    if qualified.empty:
        return pd.DataFrame(), {
            "skipped_quality": skipped_quality,
            "skipped_margin": skipped_margin,
            "skipped_corr": 0,
            "kept_by_buffer": 0,
        }

    prev_held = set(prev_sat_codes or set())

    def is_too_correlated(cand_code: str, chosen_list: list[int]) -> bool:
        cand_ret = returns_map.get(cand_code)
        if cand_ret is None:
            return False
        for s_i in chosen_list:
            sel_ret = returns_map.get(str(qualified.loc[s_i, "Code"]))
            if sel_ret is not None:
                aligned = pd.concat([cand_ret, sel_ret], axis=1).dropna()
                if len(aligned) >= 20:
                    cv = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                    if not np.isnan(cv) and cv > max_pair_corr:
                        return True
        return False

    selected_idx: list[int] = []
    hold_status_map: dict[int, str] = {}
    skipped_corr = 0
    kept_by_buffer = 0

    if not watch_only and prev_held:
        buffer_slice = qualified.head(rank_buffer_hold_n)
        for idx, r in buffer_slice.iterrows():
            if len(selected_idx) >= watch_target_n:
                break
            code = str(r["Code"])
            if code in prev_held:
                if not is_too_correlated(code, selected_idx):
                    i_int = int(idx)
                    selected_idx.append(i_int)
                    hold_status_map[i_int] = f"續抱(前{rank_buffer_hold_n}緩衝)"
                    kept_by_buffer += 1
                else:
                    skipped_corr += 1

    for idx, r in qualified.iterrows():
        if len(selected_idx) >= watch_target_n:
            break
        i_int = int(idx)
        if i_int in selected_idx:
            continue
        code = str(r["Code"])
        if not is_too_correlated(code, selected_idx):
            selected_idx.append(i_int)
            hold_status_map[i_int] = "觀察追蹤" if watch_only else ("續抱" if code in prev_held else "新進")
        else:
            skipped_corr += 1

    sat_picks = qualified.loc[selected_idx].copy()
    sat_picks["HoldStatus"] = [hold_status_map[i] for i in selected_idx]
    sat_picks = sat_picks.reset_index(drop=True)
    return sat_picks, {
        "skipped_quality": skipped_quality,
        "skipped_margin": skipped_margin,
        "skipped_corr": skipped_corr,
        "kept_by_buffer": kept_by_buffer,
    }


def build_portfolio_table(
    regime: dict[str, Any],
    sat_picks: pd.DataFrame,
    *,
    total_budget: int = 100000,
    core_ratio: float = 0.50,
    sat_ratio: float = 0.50,
    top_n: int = 4,
    disaster_sl_pct: float = 0.20,
    exdiv_map: dict[str, str] | None = None,
    tdcc_map: dict[str, dict[str, float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """組裝完整零股配置清單（相容既有 CSV 欄位結構）。"""
    exdiv_map = exdiv_map or {}
    tdcc_map = tdcc_map or {}
    pos_scale = float(regime["pos_scale"])
    watch_only = pos_scale == 0.0
    p0 = float(regime["p0"])
    ma60_0 = float(regime["ma60_0"])

    core_budget = int(round(total_budget * core_ratio * pos_scale))
    sat_unit_budget = int(round((total_budget * sat_ratio) / top_n))

    portfolio_rows: list[dict[str, Any]] = []

    if core_budget > 0:
        core_shares = int(core_budget // p0)
        core_est = int(round(core_shares * p0))
        bz0 = regime["buy_zone_0050"]
        ex_0050 = exdiv_map.get("0050", "")
        portfolio_rows.append(
            {
                "部位角色": f"核心 0050 ({int(core_ratio * pos_scale * 100)}%)",
                "市場": "ETF",
                "代號": "0050",
                "名稱": "元大台灣50",
                "總市值(億)": "—",
                "收盤價": round(p0, 2),
                "建議買進價": bz0["buy_mid"],
                "建議買進區間": bz0["zone_str"],
                "買價依據": bz0["basis"],
                "建議賣出價": "依大盤開關",
                "建議賣出區間": "破季線減半",
                "賣價依據": "核心部位依 0050 均線開關",
                "季線(60MA)": round(ma60_0, 2),
                "20%災難底線": "依大盤開關",
                "營收YoY(%)": "—",
                "累計YoY(%)": "—",
                "60日漲幅(%)": round(float(regime["mom60_0050"]), 1),
                "120日漲幅(%)": round(float(regime["mom120_0050"]), 1),
                "投信買超(張)": "—",
                "投信5日買超(張)": "—",
                "外資5日買超(張)": "—",
                "投信5日買超天數": "—",
                "營益率(%)": "—",
                "近4季現金流(億)": "—",
                "10日融資(%)": "—",
                "400張大戶(%)": "—",
                "1000張大戶(%)": "—",
                "換股狀態": "核心續抱",
                "風險標記": ex_0050 if ex_0050 else "正常",
                "綜合評分": "主控核心",
                "目標預算(元)": core_budget,
                "建議零股股數": core_shares,
                "預估投入(元)": core_est,
            }
        )

    if not sat_picks.empty:
        for _, r in sat_picks.iterrows():
            px = float(r["Close"])
            bz = calc_suggested_buy_zone(
                close=px,
                ma5=float(r["MA5"]),
                ma10=float(r["MA10"]),
                ma20=float(r["MA20"]),
                ma60=float(r["MA60"]),
                atr14=float(r["ATR14"]),
                is_etf=False,
            )
            sz = calc_suggested_sell_zone(
                close=px,
                ma60=float(r["MA60"]),
                atr14=float(r["ATR14"]),
                is_etf=False,
            )
            if watch_only:
                role_label = "觀察名單 (0%)"
                target_b = 0
                shares = 0
                est = 0
            else:
                role_label = f"衛星龍頭 ({round(sat_unit_budget / total_budget * 100, 1)}%)"
                target_b = sat_unit_budget
                shares = int(sat_unit_budget // px)
                est = int(round(shares * px))

            mcap: float | str = round(float(r["MarketCapBillion"]), 1) if pd.notna(r.get("MarketCapBillion")) else "—"
            opm: float | str = round(float(r["OpMarginPct"]), 1) if pd.notna(r.get("OpMarginPct")) else "—"
            cfo: float | str = round(float(r["CFO_TTM_B"]), 1) if pd.notna(r.get("CFO_TTM_B")) else "—"
            mg_chg: float | str = round(float(r["MarginChg10DPct"]), 1) if pd.notna(r.get("MarginChg10DPct")) else "—"

            flags: list[str] = []
            if bool(r.get("IsNotice", False)):
                flags.append("⚠️注意股")
            if isinstance(cfo, (int, float)) and cfo < 0:
                flags.append("⚠️現金流為負")
            if isinstance(mg_chg, (int, float)) and mg_chg > 30.0:
                flags.append("🔥融資過熱")
            ex_tag = exdiv_map.get(str(r["Code"]).strip(), "")
            if ex_tag:
                flags.append(ex_tag)
            risk_flag = "／".join(flags) if flags else "正常"

            td_info = tdcc_map.get(str(r["Code"]).strip(), {})
            big400: float | str = td_info.get("big400_pct", "—")
            big1000: float | str = td_info.get("big1000_pct", "—")

            portfolio_rows.append(
                {
                    "部位角色": role_label,
                    "市場": r["Market"],
                    "代號": r["Code"],
                    "名稱": r["Name"],
                    "總市值(億)": mcap,
                    "收盤價": round(px, 2),
                    "建議買進價": bz["buy_mid"],
                    "建議買進區間": bz["zone_str"],
                    "買價依據": bz["basis"],
                    "建議賣出價": sz["sell_mid"],
                    "建議賣出區間": sz["zone_str"],
                    "賣價依據": sz["basis"],
                    "季線(60MA)": round(float(r["MA60"]), 2),
                    "20%災難底線": round(px * (1.0 - disaster_sl_pct), 2),
                    "營收YoY(%)": round(float(r["RevYoY"]), 1),
                    "累計YoY(%)": round(float(r["CumYoY"]), 1),
                    "60日漲幅(%)": round(float(r["Mom60"]) * 100.0, 1),
                    "120日漲幅(%)": round(float(r["Mom120"]) * 100.0, 1),
                    "投信買超(張)": int(round(float(r["TrustNet"]) / 1000.0)),
                    "投信5日買超(張)": int(round(float(r["TrustNet5D"]) / 1000.0)),
                    "外資5日買超(張)": int(round(float(r.get("ForeignNet5D", 0.0)) / 1000.0)),
                    "投信5日買超天數": int(r["TrustBuyDays5D"]),
                    "營益率(%)": opm,
                    "近4季現金流(億)": cfo,
                    "10日融資(%)": mg_chg,
                    "400張大戶(%)": big400,
                    "1000張大戶(%)": big1000,
                    "換股狀態": str(r.get("HoldStatus", "觀察追蹤" if watch_only else "新進")),
                    "風險標記": risk_flag,
                    "綜合評分": round(float(r["FinalScore"]), 3),
                    "目標預算(元)": target_b,
                    "建議零股股數": shares,
                    "預估投入(元)": est,
                }
            )

    total_invested = sum(int(item["預估投入(元)"]) for item in portfolio_rows)
    cash_reserve = max(0, total_budget - total_invested)
    actual_invest_pct = round(total_invested / total_budget * 100.0, 1)

    portfolio_rows.append(
        {
            "部位角色": f"現金保留 ({round(cash_reserve / total_budget * 100, 1)}%)",
            "市場": "CASH",
            "代號": "TWD",
            "名稱": "避險現金 / 零股餘額",
            "總市值(億)": "—",
            "收盤價": 1.00,
            "建議買進價": "—",
            "建議買進區間": "—",
            "買價依據": "—",
            "建議賣出價": "—",
            "建議賣出區間": "—",
            "賣價依據": "—",
            "季線(60MA)": "—",
            "20%災難底線": "—",
            "營收YoY(%)": "—",
            "累計YoY(%)": "—",
            "60日漲幅(%)": "—",
            "120日漲幅(%)": "—",
            "投信買超(張)": "—",
            "投信5日買超(張)": "—",
            "外資5日買超(張)": "—",
            "投信5日買超天數": "—",
            "營益率(%)": "—",
            "近4季現金流(億)": "—",
            "10日融資(%)": "—",
            "400張大戶(%)": "—",
            "1000張大戶(%)": "—",
            "換股狀態": "—",
            "風險標記": "—",
            "綜合評分": "—",
            "目標預算(元)": cash_reserve,
            "建議零股股數": 0,
            "預估投入(元)": cash_reserve,
        }
    )

    stats = {
        "total_invested": total_invested,
        "cash_reserve": cash_reserve,
        "actual_invest_pct": actual_invest_pct,
    }
    return pd.DataFrame(portfolio_rows), stats


def build_rebalance_action_plan(
    real_holdings: pd.DataFrame | None,
    display_df: pd.DataFrame,
    market_info: dict[str, Any],
    regime: dict[str, Any],
    *,
    exdiv_map: dict[str, str] | None = None,
    disaster_sl_pct: float = 0.20,
    rebalance_min_delta_twd: int = 3000,
    fallback_price_fetcher: Callable[[str], float] | None = None,
) -> dict[str, Any]:
    """比對真實長線持股與本期目標配置，產出明確的買賣股數與 20% 災難底線檢核。"""
    exdiv_map = exdiv_map or {}
    if real_holdings is None or real_holdings.empty:
        return {
            "has_holdings": False,
            "rows": [],
            "total_cost": 0,
            "total_value": 0,
            "total_pnl": 0,
            "total_ret_pct": 0.0,
        }

    target_map: dict[str, dict[str, Any]] = {}
    for _, r in display_df.iterrows():
        code = str(r.get("代號", "")).strip()
        if code in ("TWD", ""):
            continue
        role = str(r.get("部位角色", ""))
        t_shares = 0 if role.startswith("觀察") else int(pd.to_numeric(r.get("建議零股股數", 0), errors="coerce") or 0)
        target_map[code] = {
            "role": role,
            "name": str(r.get("名稱", code)),
            "market": str(r.get("市場", "")),
            "price": float(pd.to_numeric(r.get("收盤價", np.nan), errors="coerce")),
            "buy_mid": r.get("建議買進價", "—"),
            "target_shares": t_shares,
            "target_amt": 0 if role.startswith("觀察") else int(pd.to_numeric(r.get("預估投入(元)", 0), errors="coerce") or 0),
        }

    all_df = market_info.get("all_stocks", pd.DataFrame())
    raw_q = market_info.get("twse_raw_quotes", pd.DataFrame())
    px_lookup: dict[str, tuple[float, str, str]] = {"0050": (float(regime["p0"]), "ETF", "元大台灣50")}
    if isinstance(raw_q, pd.DataFrame) and not raw_q.empty:
        for _, r in raw_q.iterrows():
            c = str(r.get("Code", "")).strip()
            p = float(pd.to_numeric(r.get("Close", np.nan), errors="coerce"))
            if c and np.isfinite(p) and p > 0:
                mkt_guess = "ETF" if c.startswith("00") else "上市"
                px_lookup[c] = (p, mkt_guess, str(r.get("Name", c)))
    if isinstance(all_df, pd.DataFrame) and not all_df.empty:
        for _, r in all_df.iterrows():
            c = str(r.get("Code", "")).strip()
            p = float(pd.to_numeric(r.get("Close", np.nan), errors="coerce"))
            if c and np.isfinite(p) and p > 0:
                px_lookup[c] = (p, str(r.get("Market", "")), str(r.get("Name", c)))

    buy_fee = 0.001425
    sell_fee = 0.001425
    pos_scale = float(regime["pos_scale"])

    action_rows: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    total_cost = 0.0
    total_net_val = 0.0

    for _, h in real_holdings.iterrows():
        code = str(h["代號"]).strip()
        seen_codes.add(code)
        shares = int(round(float(h["股數"])))
        cost_px = float(h["買進均價"])
        mkt = str(h.get("市場", "")).strip()
        name = str(h.get("名稱", code)).strip()
        h_type = str(h.get("類型", "核心" if code == "0050" else "衛星")).strip()

        if code in px_lookup:
            curr_px, auto_mkt, auto_name = px_lookup[code]
            if not mkt or mkt.lower() == "nan":
                mkt = auto_mkt
            if not name or name.lower() == "nan" or name == code:
                name = auto_name
        elif fallback_price_fetcher is not None:
            sfx = ".TWO" if mkt == "上櫃" else ".TW"
            curr_px = float(fallback_price_fetcher(f"{code}{sfx}"))
        else:
            curr_px = np.nan

        is_etf = (code == "0050") or (mkt == "ETF")
        tax_rate = 0.001 if is_etf else 0.003

        if np.isfinite(curr_px) and curr_px > 0 and cost_px > 0:
            cost_amt = shares * cost_px * (1.0 + buy_fee)
            net_val = shares * curr_px * (1.0 - sell_fee - tax_rate)
            pnl: int | str = int(round(net_val - cost_amt))
            ret_pct: float | str = round((net_val / cost_amt - 1.0) * 100.0, 2)
            total_cost += cost_amt
            total_net_val += net_val
            disaster_sl = round(cost_px * (1.0 - disaster_sl_pct), 2)
            hit_disaster = (not is_etf) and (curr_px <= disaster_sl)
        else:
            pnl = "—"
            ret_pct = "—"
            hit_disaster = False

        tgt = target_map.get(code)
        t_shares = int(tgt["target_shares"]) if tgt else 0
        delta_sh = t_shares - shares
        delta_twd = abs(delta_sh * curr_px) if (np.isfinite(curr_px) and curr_px > 0) else 0.0

        ex_note = f"（{exdiv_map[code]}）" if code in exdiv_map else ""
        is_custom_etf = is_etf and code != "0050"

        if hit_disaster:
            action_tag = f"🛑 破底清倉 {shares:,}股{ex_note}"
            action_color = "#b91c1c"
            row_bg = "#fef2f2"
        elif is_custom_etf:
            if pos_scale == 0.0:
                action_tag = f"🔴 空手｜評估減碼或續抱{ex_note}"
                action_color = "#b45309"
                row_bg = "#fffbeb"
            else:
                action_tag = f"✅ 續抱{ex_note}"
                action_color = "#0f766e"
                row_bg = "#ffffff"
        elif pos_scale == 0.0:
            action_tag = f"🔴 空手｜賣出 {shares:,}股{ex_note}"
            action_color = "#b91c1c"
            row_bg = "#fef2f2"
        elif t_shares == 0:
            action_tag = f"🔄 賣出 {shares:,}股{ex_note}"
            action_color = "#c2410c"
            row_bg = "#fff7ed"
        elif delta_twd < rebalance_min_delta_twd:
            action_tag = f"✅ 續抱免動{ex_note}"
            action_color = "#0f766e"
            row_bg = "#ffffff"
        elif delta_sh > 0:
            action_tag = f"🟢 加碼 +{delta_sh:,}股{ex_note}"
            action_color = "#1d4ed8"
            row_bg = "#eff6ff"
        else:
            action_tag = f"🟡 減碼 {delta_sh:,}股{ex_note}"
            action_color = "#b45309"
            row_bg = "#fffbeb"

        action_rows.append(
            {
                "類型": h_type,
                "代號": code,
                "名稱": name,
                "現有股數": shares,
                "買進均價": round(cost_px, 2),
                "最新收盤": round(curr_px, 2) if np.isfinite(curr_px) else "—",
                "淨損益(元)": pnl,
                "報酬率(%)": ret_pct,
                "目標股數": t_shares,
                "建議操作": action_tag,
                "_color": action_color,
                "_bg": row_bg,
            }
        )

    for code, tgt in target_map.items():
        if code in seen_codes or int(tgt["target_shares"]) <= 0:
            continue
        bp_hint = f"（建議買價 {tgt['buy_mid']}）" if tgt["buy_mid"] not in ("—", "", None) else ""
        action_rows.append(
            {
                "類型": "核心" if code == "0050" else "衛星",
                "代號": code,
                "名稱": tgt["name"],
                "現有股數": 0,
                "買進均價": "—",
                "最新收盤": round(float(tgt["price"]), 2) if np.isfinite(float(tgt["price"])) else "—",
                "淨損益(元)": "—",
                "報酬率(%)": "—",
                "目標股數": tgt["target_shares"],
                "建議操作": f"🟢 新進買進 +{tgt['target_shares']:,} 股（約 {tgt['target_amt']:,} 元）{bp_hint}",
                "_color": "#1d4ed8",
                "_bg": "#eff6ff",
            }
        )

    tot_pnl = int(round(total_net_val - total_cost))
    tot_ret = round((total_net_val / total_cost - 1.0) * 100.0, 2) if total_cost > 0 else 0.0
    return {
        "has_holdings": True,
        "rows": action_rows,
        "total_cost": int(round(total_cost)),
        "total_value": int(round(total_net_val)),
        "total_pnl": tot_pnl,
        "total_ret_pct": tot_ret,
    }
