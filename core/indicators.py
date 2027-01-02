"""共用技術指標、趨勢平滑度與台股買賣參考區間計算（core/indicators.py）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.config import format_tw_price, round_tw_tick


def compute_atr14(ohlcv: pd.DataFrame | None) -> float:
    """計算 14 日真實波幅（ATR14），衡量個股近期真實日內震幅。"""
    if ohlcv is None or len(ohlcv) < 15:
        return 0.0
    c = ohlcv["Close"]
    h = ohlcv["High"].fillna(c) if "High" in ohlcv.columns else c
    low = ohlcv["Low"].fillna(c) if "Low" in ohlcv.columns else c
    prev_c = c.shift(1)
    tr = pd.concat([(h - low).abs(), (h - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    val = float(tr.tail(14).mean())
    return val if not np.isnan(val) else 0.0


def compute_trend_r2_60(close_series: pd.Series) -> float:
    """v4.3：計算近 60 個交易日對數收盤價線性回歸 R²（趨勢平滑度，僅獎勵正斜率多頭趨勢）。"""
    s = close_series.dropna().tail(60)
    if len(s) < 60 or bool((s <= 0).any()):
        return 0.0
    y = np.log(s.to_numpy(dtype=float))
    x = np.arange(len(y), dtype=float)
    x_c = x - x.mean()
    y_c = y - y.mean()
    ss_x = float(np.sum(x_c**2))
    ss_y = float(np.sum(y_c**2))
    cov_xy = float(x_c @ y_c)
    if ss_y <= 1e-12 or cov_xy <= 0.0:
        return 0.0
    return float(np.clip((cov_xy**2) / (ss_x * ss_y), 0.0, 1.0))


def compute_skip_momentum(close_series: pd.Series, skip_days: int = 5) -> tuple[float, float]:
    """計算 60 日與 120 日 Skip-N 動能（剔除最近 skip_days 交易日短線反轉噪音）。"""
    c = close_series.dropna()
    if len(c) < 61:
        return 0.0, 0.0
    last_c = float(c.iloc[-1])
    if skip_days > 0 and len(c) >= 61 + skip_days:
        base_skip = float(c.iloc[-1 - skip_days])
        mom60 = base_skip / float(c.iloc[-61 - skip_days]) - 1.0
        if len(c) >= 121 + skip_days:
            mom120 = base_skip / float(c.iloc[-121 - skip_days]) - 1.0
        else:
            mom120 = mom60
        return mom60, mom120
    mom60 = last_c / float(c.iloc[-61]) - 1.0
    mom120 = (last_c / float(c.iloc[-121]) - 1.0) if len(c) >= 121 else mom60
    return mom60, mom120


def calc_suggested_buy_zone(
    close: float,
    ma5: float,
    ma10: float,
    ma20: float,
    ma60: float,
    atr14: float,
    is_etf: bool = False,
) -> dict[str, float | str]:
    """依月線乖離分級 × 均線支撐 × ATR14 波動校正，計算合理分批買進區間與參考買價。"""
    atr = atr14 if atr14 > 0 else close * 0.025
    if is_etf:
        raw_high = close
        raw_low = max(ma60 if close >= ma60 else ma20, close - 0.8 * atr)
        if raw_low >= raw_high:
            raw_low = close * 0.985
        basis = "核心指數｜現價～0.8ATR分批"
    else:
        bias20 = (close / ma20 - 1.0) if ma20 > 0 else 0.0
        if bias20 <= 0.08:
            raw_high = min(close, max(ma5, close - 0.5 * atr))
            raw_low = max(ma20, close - 2.0 * atr)
            basis = "溫和起漲｜月線～5日線"
        elif bias20 <= 0.18:
            raw_high = min(close * 0.98, max(ma5, close - 1.0 * atr))
            raw_low = max(ma20, min(ma10, close - 1.5 * atr))
            basis = "中度延伸｜10日線～5日線"
        else:
            raw_high = min(close * 0.95, max(ma5, close - 1.2 * atr))
            raw_low = max(ma20, min(ma5, close - 2.0 * atr))
            basis = "高乖離拉回｜5日線～2ATR"

        raw_high = min(raw_high, close)
        if raw_low >= raw_high:
            raw_low = max(ma60, raw_high - atr)

    buy_low = round_tw_tick(raw_low, is_etf=is_etf)
    buy_high = round_tw_tick(raw_high, is_etf=is_etf)
    if buy_low > buy_high:
        buy_low, buy_high = buy_high, buy_low
    buy_mid = round_tw_tick((buy_low + buy_high) / 2.0, is_etf=is_etf)
    discount_pct = round((buy_mid / close - 1.0) * 100.0, 1) if close > 0 else 0.0
    zone_str = f"{format_tw_price(buy_low, is_etf)}～{format_tw_price(buy_high, is_etf)}"
    return {
        "buy_low": buy_low,
        "buy_high": buy_high,
        "buy_mid": buy_mid,
        "zone_str": zone_str,
        "discount_pct": discount_pct,
        "basis": basis,
    }


def calc_suggested_sell_zone(
    close: float,
    ma60: float,
    atr14: float,
    is_etf: bool = False,
) -> dict[str, float | str | None]:
    """依季線過熱乖離（+35%～+50%）× ATR14 波動倍數，計算上檔過熱分批減碼／賣出參考區間。"""
    if is_etf:
        return {
            "sell_low": None,
            "sell_high": None,
            "sell_mid": "依大盤開關",
            "zone_str": "破季線減半",
            "upside_pct": None,
            "basis": "核心部位依 0050 均線開關",
        }

    atr = atr14 if atr14 > 0 else close * 0.03
    bias_target_low = min(ma60 * 1.35, close * 1.25) if ma60 > 0 else close * 1.20
    bias_target_high = min(ma60 * 1.50, close * 1.40) if ma60 > 0 else close * 1.35

    raw_low = max(close * 1.15, bias_target_low, close + 2.5 * atr)
    raw_high = max(raw_low * 1.10, bias_target_high, close + 4.5 * atr)

    sell_low = round_tw_tick(raw_low, is_etf=False)
    sell_high = round_tw_tick(raw_high, is_etf=False)
    if sell_low >= sell_high:
        sell_high = round_tw_tick(sell_low * 1.08, is_etf=False)
    sell_mid = round_tw_tick((sell_low + sell_high) / 2.0, is_etf=False)
    upside_pct = round((sell_mid / close - 1.0) * 100.0, 1) if close > 0 else 0.0
    zone_str = f"{format_tw_price(sell_low, False)}～{format_tw_price(sell_high, False)}"
    return {
        "sell_low": sell_low,
        "sell_high": sell_high,
        "sell_mid": sell_mid,
        "zone_str": zone_str,
        "upside_pct": upside_pct,
        "basis": "過熱減碼｜季線乖離35~50%／ATR",
    }
