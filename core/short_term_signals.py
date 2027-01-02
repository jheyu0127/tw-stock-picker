"""短線波段雷達訊號引擎與風險閘門（core/short_term_signals.py｜v4.0）。

所有訊號判定、隔夜風險閘門、二次籌碼防雷、Top-10 續榜名單與資金上限正規化皆抽離為純函式，
不直接執行網路請求，便於以固定假資料進行決定性快照與邊界測試。
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from core.config import format_tw_price, round_tw_tick
from core.indicators import compute_atr14
from core.logging_utils import get_logger

logger = get_logger("core.short_term_signals")


def compute_night_buy_shift(overnight: dict[str, Any]) -> tuple[float, str]:
    """依台指期夜盤漲跌幅動態微調隔日可買進區間基準，貼近 09:00 真實開盤價。"""
    tx_n = overnight.get("tx", {}).get("night")
    if not tx_n:
        return 0.0, "無夜盤校正"
    npct = float(tx_n.get("pct", 0.0))
    if npct <= -0.3:
        shift = max(-0.012, (npct / 100.0) * 0.50)
        return shift, f"夜盤校正 {shift * 100:+.2f}%"
    if npct >= 0.5:
        shift = min(0.008, (npct / 100.0) * 0.30)
        return shift, f"夜盤校正 {shift * 100:+.2f}%"
    return 0.0, "夜盤持平"


def filter_relevant_news(code: str, name: str, raw_news: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """過濾 Google News RSS 雜訊：只保留標題包含公司簡稱或台股代號的相關新聞。"""
    cleaned = []
    for item in raw_news:
        title = str(item.get("title", ""))
        if (name and name in title) or (code and code in title):
            cleaned.append(item)
    return cleaned[:3]


def sync_stock_tail_with_today(
    ohlcv: pd.DataFrame | None,
    quote_date_str: str,
    close_px: float,
    trade_vol: float,
    open_px: float = np.nan,
    high_px: float = np.nan,
    low_px: float = np.nan,
) -> pd.DataFrame:
    """若證交所／櫃買中心最新真實收盤日比 Yahoo 晚，以官方完整 OHLCV 補齊尾端。"""
    if ohlcv is None or ohlcv.empty:
        return pd.DataFrame() if ohlcv is None else ohlcv
    if not quote_date_str or quote_date_str == "未知":
        return ohlcv
    try:
        tw_dt = pd.to_datetime(quote_date_str)
        last_dt = pd.to_datetime(ohlcv.index.max())
        if tw_dt > last_dt and np.isfinite(close_px) and close_px > 0:
            op = float(open_px) if (np.isfinite(open_px) and open_px > 0) else close_px
            hi = float(high_px) if (np.isfinite(high_px) and high_px > 0) else max(op, close_px)
            lo = float(low_px) if (np.isfinite(low_px) and low_px > 0) else min(op, close_px)
            add = pd.DataFrame(
                {
                    "Open": [op],
                    "High": [hi],
                    "Low": [lo],
                    "Close": [close_px],
                    "Volume": [trade_vol if np.isfinite(trade_vol) else 0.0],
                },
                index=[tw_dt],
            )
            return pd.concat([ohlcv, add]).sort_index()
    except Exception as exc:  # noqa: BLE001
        logger.warning("補齊個股尾端官方報價失敗（quote_date=%s）：%s", quote_date_str, exc)
    return ohlcv


def summarize_macro_ticker(df: pd.DataFrame | None) -> dict[str, Any] | None:
    """整理單一總經指數（^SOX / TSM / ^VIX）近一日漲跌與季線乖離。"""
    if df is None or len(df) < 2:
        return None
    c = df["Close"]
    last_c = float(c.iloc[-1])
    prev_c = float(c.iloc[-2])
    ret1 = (last_c / prev_c - 1.0) * 100.0 if prev_c > 0 else 0.0
    ma60 = float(c.tail(60).mean()) if len(c) >= 60 else np.nan
    bias60 = (last_c / ma60 - 1.0) * 100.0 if (np.isfinite(ma60) and ma60 > 0) else np.nan
    return {
        "date": c.index[-1].strftime("%Y-%m-%d"),
        "close": round(last_c, 2),
        "ret1_pct": round(ret1, 2),
        "bias60_pct": round(bias60, 2) if np.isfinite(bias60) else None,
    }


def evaluate_overnight_risk(
    tx_info: dict[str, Any],
    sox: dict[str, Any] | None,
    tsm: dict[str, Any] | None,
    vix: dict[str, Any] | None,
    *,
    night_tx_shock_pct: float = -1.5,
    us_tech_shock_pct: float = -2.5,
    night_gap_warn_pct: float = 1.5,
) -> dict[str, Any]:
    """整合台指期全、費半、台積電 ADR 與 VIX 隔夜風險判讀（純函式）。"""
    shock_reasons: list[str] = []
    gap_warnings: list[str] = []

    if tx_info.get("night") is not None:
        npct = float(tx_info["night"]["pct"])
        if npct <= night_tx_shock_pct:
            shock_reasons.append(f"台指期夜盤大跌 {npct:+.2f}%（{tx_info['night']['chg']:+.0f} 點）")
        elif npct >= night_gap_warn_pct:
            gap_warnings.append(f"台指期夜盤大漲 {npct:+.2f}%（{tx_info['night']['chg']:+.0f} 點），開盤極易向上跳空")

    if sox is not None:
        if float(sox["ret1_pct"]) <= us_tech_shock_pct:
            shock_reasons.append(f"費城半導體重挫 {sox['ret1_pct']:+.2f}%")
        elif float(sox["ret1_pct"]) >= 2.5:
            gap_warnings.append(f"費城半導體大漲 {sox['ret1_pct']:+.2f}%")

    if tsm is not None and float(tsm["ret1_pct"]) <= us_tech_shock_pct:
        shock_reasons.append(f"台積電 ADR 重挫 {tsm['ret1_pct']:+.2f}%")

    if vix is not None and float(vix["close"]) >= 28.0:
        shock_reasons.append(f"VIX 恐慌飆升至 {vix['close']:.1f}")

    return {
        "tx": tx_info,
        "sox": sox,
        "tsm": tsm,
        "vix": vix,
        "overnight_shock": len(shock_reasons) > 0,
        "shock_reasons": shock_reasons,
        "gap_warnings": gap_warnings,
    }


def evaluate_short_term_market_gate(
    df0050: pd.DataFrame,
    overnight: dict[str, Any],
    *,
    unit_budget: int = 25000,
    max_picks: int = 4,
    defense_vol10_pct: float = 18.0,
    high_vol10_gate_pct: float = 25.0,
) -> dict[str, Any]:
    """依據 0050 月/季線、10 日年化波動率與隔夜急殺判定短線風險閘門與單筆預算。"""
    if df0050 is None or len(df0050) < 60:
        raise RuntimeError(f"0050.TW 日 K 不足 60 筆（目前 {0 if df0050 is None else len(df0050)} 筆），無法判定短線閘門。")
    c0 = df0050["Close"]
    p0 = float(c0.iloc[-1])
    ma20_0 = float(c0.tail(20).mean())
    ma60_0 = float(c0.tail(60).mean())
    mom60_0050 = (p0 / float(c0.iloc[-61]) - 1.0) if len(c0) >= 61 else 0.0
    ret1_0 = np.log(c0 / c0.shift(1)).dropna()
    vol10_0_pct = round(float(ret1_0.tail(10).std() * np.sqrt(252.0)) * 100.0, 1) if len(ret1_0) >= 10 else 0.0
    latest_0050_date = c0.index[-1].strftime("%Y-%m-%d")

    defense_half_mode = False
    if p0 >= ma60_0:
        if p0 < ma20_0 or vol10_0_pct >= defense_vol10_pct:
            market_mode = "DEFENSE_HALF"
            watch_only = False
            defense_half_mode = True
            def_reason = "0050 跌破月線" if p0 < ma20_0 else f"10日波動升溫至 {vol10_0_pct:.1f}% ≥ {defense_vol10_pct:.0f}%"
            gate_title = f"🟡 短線防禦半倉模式（{def_reason}｜單筆 {unit_budget // 2:,} 元，4 檔共 5 萬元）"
            gate_color = "#d97706"
            gate_note = (
                f"0050 收盤 {p0:.2f} 仍守穩季線 {ma60_0:.2f}（月線 {ma20_0:.2f}｜10日波動 {vol10_0_pct:.1f}%），"
                "啟動兩段式防禦半倉（0.5x）並優先啟用低回撤 W2 五日淺回檔補位。"
            )
        else:
            market_mode = "ACTIVE"
            watch_only = False
            gate_title = f"🟢 短線多頭滿倉模式（0050 站穩月季線｜單筆 {unit_budget:,} 元，補滿 {max_picks} 檔）"
            gate_color = "#dc2626"
            gate_note = (
                f"0050 收盤 {p0:.2f} 站穩月線 {ma20_0:.2f} 與季線 {ma60_0:.2f}（10日年化波動 {vol10_0_pct:.1f}%），"
                "多頭順風開放 W2／M2 正期望雙核心滿編訊號。"
            )
    elif p0 >= ma20_0:
        market_mode = "CAUTIOUS_WATCH"
        watch_only = True
        gate_title = "🟡 短線反彈觀察模式（0050 站回月線但低於季線｜0 元空手觀察，待站上季線再出手）"
        gate_color = "#d97706"
        gate_note = (
            f"0050 收盤 {p0:.2f} 雖站回月線 {ma20_0:.2f}，惟仍在季線 {ma60_0:.2f} 下方（10日波動 {vol10_0_pct:.1f}%）；"
            f"對齊 10 年去過度擬合紀律，季線下不硬做短多，僅列 Top {max_picks} 觀察。"
        )
    else:
        market_mode = "WATCH_ONLY"
        watch_only = True
        gate_title = f"🔴 短線空頭避險模式（0050 低於月線與季線｜0 元空手，僅列 Top {max_picks} 觀察訊號）"
        gate_color = "#16a34a"
        gate_note = (
            f"0050 收盤 {p0:.2f} 同時低於月線 {ma20_0:.2f} 與季線 {ma60_0:.2f}（10日波動 {vol10_0_pct:.1f}%）；"
            "空頭逆風期嚴守 0 元觀望。"
        )

    high_vol_guard = vol10_0_pct >= high_vol10_gate_pct
    if high_vol_guard and not watch_only:
        market_mode = "HIGH_VOL_GUARD"
        watch_only = True
        gate_title = f"🌊 0050 高波動防雷警戒（10日年化波動 {vol10_0_pct:.1f}% ≥ {high_vol10_gate_pct:.0f}% → 今日暫緩進場，轉 0 股觀察）"
        gate_color = "#b91c1c"
        gate_note = (
            f"0050 近 10 日年化波動率攀升至 {vol10_0_pct:.1f}%（超過 {high_vol10_gate_pct:.0f}% 警戒線）；"
            "歷史回測證實高波區間短線勝率顯著下滑，今日嚴守 0 股觀望。"
        )
    elif high_vol_guard and watch_only:
        gate_note += f" 🌊 另偵測到 0050 近 10 日年化波動率達 {vol10_0_pct:.1f}%（≥ {high_vol10_gate_pct:.0f}% 高波地雷區），盤勢劇烈震盪，更須嚴守空手。"

    if overnight.get("overnight_shock") and not watch_only:
        market_mode = "OVERNIGHT_SHOCK"
        watch_only = True
        gate_title = "🚨 隔夜重挫降溫警戒（費半／TSM／台指夜盤急殺 → 今日暫緩進場，轉 0 股觀察）"
        gate_color = "#b91c1c"
        gate_note = f"觸發原因：{'；'.join(overnight['shock_reasons'])}。開盤易大幅跳空向下，避免盲目接刀，今日改列觀察追蹤。"
    elif overnight.get("overnight_shock") and watch_only:
        gate_note += f" 另偵測到隔夜重挫（{'；'.join(overnight['shock_reasons'])}），開盤波動加劇，更須嚴守空手。"
    elif overnight.get("gap_warnings"):
        gate_note += f" ⚡ 提醒：{'；'.join(overnight['gap_warnings'])}，請嚴守「跳空逾 +3% 放棄不追」紀律！"

    active_budget = 0 if watch_only else (unit_budget // 2 if defense_half_mode else unit_budget)
    return {
        "p0": p0,
        "ma20_0": ma20_0,
        "ma60_0": ma60_0,
        "mom60_0050": mom60_0050,
        "vol10_0_pct": vol10_0_pct,
        "latest_0050_date": latest_0050_date,
        "market_mode": market_mode,
        "watch_only": watch_only,
        "defense_half_mode": defense_half_mode,
        "high_vol_guard": high_vol_guard,
        "gate_title": gate_title,
        "gate_color": gate_color,
        "gate_note": gate_note,
        "active_budget": active_budget,
    }


def evaluate_single_stock_signal(
    row: dict[str, Any] | pd.Series,
    ohlcv: pd.DataFrame,
    *,
    mom60_0050: float,
    night_shift: float,
    night_shift_label: str,
    active_budget: int,
    watch_only: bool,
    min_avg_val_20: float = 150_000_000.0,
    close_sl_pct: float = 0.10,
    tp_ref_pct: float = 0.16,
) -> tuple[dict[str, Any] | None, str]:
    """對單一標的執行 v4.0 短線訊號評估（W2 強勢五日淺回檔 ➔ M2 風險調整品質動能 ➔ R 季線備援）。

    回傳 `(signal_dict | None, skip_reason)`；`skip_reason` 可為 `""`、`"foreign_dump"` 或其他略過原因。
    """
    if ohlcv is None or len(ohlcv) < 65:
        return None, "short_history"

    c = ohlcv["Close"]
    v = ohlcv["Volume"].fillna(0.0) if "Volume" in ohlcv.columns else pd.Series(0.0, index=ohlcv.index)

    px = float(c.iloc[-1])
    prev_c = float(c.iloc[-2])
    if prev_c <= 0:
        return None, "invalid_price"
    ret1 = px / prev_c - 1.0
    if ret1 > 0.085 or ret1 < -0.085:
        return None, "daily_limit_filter"
    if float(c.pct_change().tail(20).abs().max()) > 0.115:
        return None, "ipo_no_limit_filter"

    ma20 = float(c.tail(20).mean())
    ma60 = float(c.tail(60).mean())
    avg_val_20 = float((c * v).tail(20).mean())
    if avg_val_20 < min_avg_val_20:
        return None, "low_liquidity"

    ret5 = px / float(c.iloc[-6]) - 1.0 if len(c) >= 6 else 0.0
    mom60 = px / float(c.iloc[-61]) - 1.0
    mom120 = (px / float(c.iloc[-121]) - 1.0) if len(c) >= 121 else mom60
    if len(c) >= 66:
        c_s5 = float(c.iloc[-6])
        mom60_skip5 = c_s5 / float(c.iloc[-66]) - 1.0
        mom120_skip5 = (c_s5 / float(c.iloc[-126]) - 1.0) if len(c) >= 126 else mom60_skip5
    else:
        mom60_skip5 = mom60
        mom120_skip5 = mom120

    rs60 = mom60 - mom60_0050
    bias20 = px / ma20 - 1.0
    bias60 = px / ma60 - 1.0
    ret_s60 = c.pct_change().dropna().tail(60)
    vol60_ann = float(ret_s60.std() * np.sqrt(252.0)) if len(ret_s60) >= 20 else 0.45
    vol_safe = float(np.clip(vol60_ann if np.isfinite(vol60_ann) else 0.45, 0.18, 1.20))
    atr14 = compute_atr14(ohlcv)
    if atr14 <= 0:
        atr14 = px * 0.03

    log_c60 = np.log(c.tail(60).where(c.tail(60) > 0).to_numpy(dtype=float))
    if len(log_c60) == 60 and np.all(np.isfinite(log_c60)) and log_c60[-1] > log_c60[0]:
        cc60 = float(np.corrcoef(np.arange(60, dtype=float), log_c60)[0, 1])
        r2_60 = (cc60 * cc60) if np.isfinite(cc60) else 0.0
    else:
        r2_60 = 0.0
    qual_mom_s5 = (0.60 * mom60_skip5 + 0.40 * mom120_skip5) * (0.75 + 0.25 * r2_60)
    risk_adj_mom = qual_mom_s5 / vol_safe

    raw_rev_sust = row.get("RevSustained")
    raw_rev_yoy = row.get("RevYoY")
    rev_sust = (
        float(raw_rev_sust)
        if (raw_rev_sust is not None and pd.notna(raw_rev_sust))
        else (float(raw_rev_yoy) if (raw_rev_yoy is not None and pd.notna(raw_rev_yoy)) else float(np.nan))
    )
    rev_yoy_disp = float(raw_rev_yoy) if (raw_rev_yoy is not None and pd.notna(raw_rev_yoy)) else rev_sust
    rev_ok = (not np.isfinite(rev_sust)) or (rev_sust > 0.0)
    rev_clipped = float(np.clip(rev_sust if np.isfinite(rev_sust) else 0.0, -20.0, 150.0))

    trust_5d = float(row.get("TrustNet5D", 0.0)) / 1000.0
    foreign_5d = float(row.get("ForeignNet5D", 0.0)) / 1000.0
    trust_days = int(row.get("TrustBuyDays5D", 0))
    vol_5d_lots = float(v.tail(5).sum()) / 1000.0
    foreign_ratio_5d = (foreign_5d / (vol_5d_lots + 1.0)) * 100.0 if vol_5d_lots > 0 else 0.0
    inst_ratio_5d = ((trust_5d + foreign_5d) / (vol_5d_lots + 1.0)) * 100.0 if vol_5d_lots > 0 else 0.0

    if foreign_ratio_5d < -5.0 and inst_ratio_5d < -1.0:
        return None, "foreign_dump"

    matched_type: str | None = None
    matched_code = ""
    matched_reason = ""
    score = 0.0
    foreign_bonus = 1.5 if foreign_5d > 0 else 0.0

    if (
        px > ma20 > ma60
        and mom60_skip5 > 0.10
        and rs60 > 0.0
        and rev_ok
        and -0.08 <= ret5 <= 0.01
        and bias60 <= 0.25
        and bias20 <= 0.06
    ):
        matched_code = "W2"
        matched_type = "🌊 W2｜強勢五日淺回檔"
        rev_txt = f"，營收YoY {rev_yoy_disp:+.1f}%" if np.isfinite(rev_yoy_disp) else ""
        matched_reason = (
            f"相對0050強勢(RS60 {rs60 * 100:+.1f}%)且近5日淺回檔 {ret5 * 100:+.1f}%，"
            f"Skip5動能 {mom60_skip5 * 100:+.1f}%（R² {r2_60:.2f}、波動 {vol60_ann * 100:.0f}%{rev_txt}）"
        )
        score = 200.0 + risk_adj_mom * 35.0 + rev_clipped * 0.10 + foreign_bonus
    elif (
        px > ma20 > ma60
        and mom60_skip5 > 0.05
        and rs60 > 0.0
        and rev_ok
        and bias60 <= 0.28
        and bias20 <= 0.10
    ):
        matched_code = "M2"
        matched_type = "🔥 M2｜風險調整品質動能"
        rev_txt = f"，營收YoY {rev_yoy_disp:+.1f}%" if np.isfinite(rev_yoy_disp) else ""
        matched_reason = (
            f"站穩月季線且相對0050強勢(RS60 {rs60 * 100:+.1f}%)，"
            f"Skip5動能 {mom60_skip5 * 100:+.1f}%（趨勢R² {r2_60:.2f}、波動 {vol60_ann * 100:.0f}%{rev_txt}）"
        )
        score = 100.0 + risk_adj_mom * 40.0 + rev_clipped * 0.12 + foreign_bonus
    elif px > ma60 and rev_ok:
        matched_code = "R"
        matched_type = "🛡️ R｜季線抗跌觀察"
        rev_txt = f"，營收YoY {rev_yoy_disp:+.1f}%" if np.isfinite(rev_yoy_disp) else ""
        matched_reason = f"大盤逆風下仍守穩季線（{ma60:.1f}），風險調整品質動能領先{rev_txt}"
        score = 10.0 + risk_adj_mom * 35.0 + rev_clipped * 0.12 + foreign_bonus

    if not matched_type:
        return None, "no_signal"

    anchor_px = px * (1.0 + night_shift)
    entry_low = round_tw_tick(max(anchor_px * 0.990, anchor_px - 0.30 * atr14))
    entry_high = round_tw_tick(min(anchor_px * 1.010, anchor_px + 0.30 * atr14, px * 1.018))
    if entry_low >= entry_high:
        entry_low = round_tw_tick(anchor_px * 0.992)
        entry_high = round_tw_tick(anchor_px * 1.008)
    chase_abort = round_tw_tick(px * 1.030)
    sl_px = round_tw_tick(anchor_px * (1.0 - close_sl_pct))
    tp_target = round_tw_tick(max(anchor_px * (1.0 + tp_ref_pct), anchor_px + 3.0 * atr14))
    tp_pct = round((tp_target / anchor_px - 1.0) * 100.0, 1)

    shares = int(active_budget // anchor_px) if active_budget > 0 else 0
    est_amt = int(round(shares * anchor_px))
    max_risk_twd = int(round(est_amt * (close_sl_pct + 0.00985))) if est_amt > 0 else 0

    mcap_raw = row.get("MarketCapBillion")
    code = str(row["Code"]).strip()
    signal = {
        "訊號類型": matched_type,
        "代號": code,
        "市場": str(row.get("Market", "上市")),
        "名稱": str(row.get("Name", code)),
        "總市值(億)": round(float(mcap_raw), 1) if (mcap_raw is not None and pd.notna(mcap_raw)) else "—",
        "前日收盤": round(px, 2),
        "當日漲跌(%)": round(ret1 * 100.0, 2),
        "可買進區間": f"{format_tw_price(entry_low)}～{format_tw_price(entry_high)}",
        "買價基準": night_shift_label,
        "跳空放棄價": format_tw_price(chase_abort),
        "停利點": format_tw_price(tp_target),
        "停利幅度(%)": tp_pct,
        "收盤硬停損(-10%)": format_tw_price(sl_px),
        "投信5日(張)": int(round(trust_5d)),
        "外資5日(張)": int(round(foreign_5d)),
        "法人5日佔比(%)": round(inst_ratio_5d, 1),
        "投信連買天數": trust_days,
        "注意股": "⚠️注意股" if bool(row.get("IsNotice", False)) else "正常",
        "觸發原因": matched_reason,
        "建議零股股數": shares,
        "預估投入(元)": est_amt,
        "最大風險(元)": max_risk_twd,
        "倉位層級": "觀察 (0%)" if watch_only else "標準 1.0x",
        "_strat_code": matched_code,
        "_anchor_px": anchor_px,
        "_bmult": 1.0,
        "_score": score,
    }
    return signal, ""


def apply_secondary_filters_and_select(
    top_for_eval: list[dict[str, Any]],
    returns_map: dict[str, pd.Series],
    *,
    kronos_map: dict[str, dict[str, Any]],
    st_chips_map: dict[str, dict[str, Any]],
    tdcc_map: dict[str, dict[str, float]],
    exdiv_map: dict[str, str],
    active_budget: int,
    watch_only: bool,
    defense_half_mode: bool,
    deadline_str: str,
    max_picks: int = 4,
    rollover_rank_n: int = 10,
    max_short_corr: float = 0.70,
    close_sl_pct: float = 0.10,
    news_fetcher: Callable[[str, str], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """套用 Kronos 評分分級、注意股半倉、高殖利率除息降分、融資／當沖／借券防雷、相關性去重與總資金上限正規化。"""
    candidates = [dict(item) for item in top_for_eval]

    for s in candidates:
        code = str(s["代號"])
        km = kronos_map.get(code)
        if km:
            s["_score"] += float(km["bonus"])
            s["Kronos 7日預測(%)"] = km["pred_ret_7d"]
            s["Kronos AI判讀"] = km["badge"]
            s["_kronos_color"] = km["color"]
            s["_kronos_max_up"] = km["pred_max_up_7d"]
            bmult = float(km.get("budget_mult", 1.0))
            tlabel = str(km.get("tier_label", "標準 1.0x"))
        else:
            s["Kronos 7日預測(%)"] = "—"
            s["Kronos AI判讀"] = "—"
            s["_kronos_color"] = "#64748b"
            s["_kronos_max_up"] = None
            bmult = 1.0
            tlabel = "標準 1.0x"

        if s["注意股"] != "正常":
            bmult = min(bmult, 0.5)
            tlabel = "注意股限半倉 0.5x"
            s["_score"] -= 8.0
        elif defense_half_mode:
            tlabel = f"防禦半倉×{bmult:.2g}"

        s["_bmult"] = bmult
        tiered_budget = int(round(active_budget * bmult)) if active_budget > 0 else 0
        anc_px = float(s["_anchor_px"])
        sh_adj = int(tiered_budget // anc_px) if tiered_budget > 0 else 0
        amt_adj = int(round(sh_adj * anc_px))
        s["建議零股股數"] = sh_adj
        s["預估投入(元)"] = amt_adj
        s["最大風險(元)"] = int(round(amt_adj * (close_sl_pct + 0.00985))) if amt_adj > 0 else 0
        s["倉位層級"] = f"觀察 ({tlabel})" if watch_only else tlabel

        ex_txt = exdiv_map.get(code, "無")
        if ex_txt != "無":
            m_cash = re.search(r"\(([0-9.]+)元\)", ex_txt)
            if m_cash and anc_px > 0:
                div_yld = float(m_cash.group(1)) / anc_px * 100.0
                if div_yld >= 3.0:
                    s["_score"] -= 5.0
                    ex_txt = f"{ex_txt} ⚠️殖利率{div_yld:.1f}%"
        s["7日除權息預告"] = ex_txt

        sc = st_chips_map.get(code, {})
        mg_chg = sc.get("MarginChg10DPct", np.nan)
        s["_mg_chg"] = float(mg_chg) if pd.notna(mg_chg) else np.nan
        if pd.notna(mg_chg) and float(mg_chg) > 30.0:
            s["_score"] -= 6.0
            s["融資警示"] = "🔥融資過熱"
        else:
            s["融資警示"] = "正常"

        dt_pct = sc.get("DayTradePct", np.nan)
        lf_pct = sc.get("LendFee5DPct", np.nan)
        s["_dt_pct"] = float(dt_pct) if pd.notna(dt_pct) else np.nan
        s["_lend_fee"] = float(lf_pct) if pd.notna(lf_pct) else np.nan
        s["前日當沖比(%)"] = round(float(dt_pct), 1) if pd.notna(dt_pct) else "—"
        s["5日借券費率(%)"] = round(float(lf_pct), 2) if pd.notna(lf_pct) else "—"

        td = tdcc_map.get(code, {})
        s["400張大戶(%)"] = td.get("big400_pct", "—")
        s["1000張大戶(%)"] = td.get("big1000_pct", "—")

    candidates.sort(key=lambda x: float(x["_score"]), reverse=True)

    rollover_top10_codes: list[str] = []
    for s in candidates:
        dt_pct = s.get("_dt_pct", np.nan)
        lf_pct = s.get("_lend_fee", np.nan)
        if (pd.notna(dt_pct) and float(dt_pct) >= 45.0) or (pd.notna(lf_pct) and float(lf_pct) >= 3.0):
            continue
        if len(rollover_top10_codes) < rollover_rank_n:
            rollover_top10_codes.append(str(s["代號"]))

    final_picks: list[dict[str, Any]] = []
    skipped_corr = 0
    skipped_daytrade = 0
    skipped_lendfee = 0

    for s in candidates:
        if len(final_picks) >= max_picks:
            break
        dt_pct = s.get("_dt_pct", np.nan)
        if pd.notna(dt_pct) and float(dt_pct) >= 45.0:
            skipped_daytrade += 1
            continue
        lf_pct = s.get("_lend_fee", np.nan)
        if pd.notna(lf_pct) and float(lf_pct) >= 3.0:
            skipped_lendfee += 1
            continue

        cand_ret = returns_map.get(str(s["代號"]))
        too_corr = False
        if cand_ret is not None:
            for chosen in final_picks:
                sel_ret = returns_map.get(str(chosen["代號"]))
                if sel_ret is not None:
                    aligned = pd.concat([cand_ret, sel_ret], axis=1).dropna()
                    if len(aligned) >= 20:
                        cv = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                        if np.isfinite(cv) and cv > max_short_corr:
                            too_corr = True
                            break
        if too_corr:
            skipped_corr += 1
            continue

        mg_chg = s.get("_mg_chg", np.nan)
        s["10日融資(%)"] = round(float(mg_chg), 1) if pd.notna(mg_chg) else "—"
        s["時間停損日"] = deadline_str
        if news_fetcher is not None:
            raw_news = news_fetcher(str(s["代號"]), str(s["名稱"]))
            rel_news = filter_relevant_news(str(s["代號"]), str(s["名稱"]), raw_news)
            s["近7日新聞"] = "；".join([f"({n['date']}) {n['title']}" for n in rel_news]) if rel_news else "近 7 日無顯著焦點新聞"
        else:
            s["近7日新聞"] = "近 7 日無顯著焦點新聞"
        final_picks.append(s)

    max_total_cap = active_budget * max_picks
    if max_total_cap > 0 and final_picks:
        sum_mult = sum(float(item.get("_bmult", 1.0)) for item in final_picks)
        if sum_mult > max_picks:
            scale_down = max_picks / sum_mult
            for item in final_picks:
                anc_px = float(item["_anchor_px"])
                adj_bud = int(round(active_budget * float(item.get("_bmult", 1.0)) * scale_down))
                sh_n = int(adj_bud // anc_px) if anc_px > 0 else 0
                amt_n = int(round(sh_n * anc_px))
                item["建議零股股數"] = sh_n
                item["預估投入(元)"] = amt_n
                item["最大風險(元)"] = int(round(amt_n * (close_sl_pct + 0.00985))) if amt_n > 0 else 0

    for s in final_picks:
        for priv_k in ("_score", "_anchor_px", "_bmult", "_mg_chg", "_dt_pct", "_lend_fee"):
            s.pop(priv_k, None)

    return {
        "final_picks": final_picks,
        "rollover_top10_codes": rollover_top10_codes,
        "skipped_corr": skipped_corr,
        "skipped_daytrade": skipped_daytrade,
        "skipped_lendfee": skipped_lendfee,
    }
