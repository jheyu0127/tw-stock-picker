"""Kronos-mini 金融 K 線基礎模型短線推論模組（kronos_scorer.py）。

依據 4 年台股無前視偏誤回測（含 2025-09～2026-12 純模型發布後樣本外實證）：
  - 對短線候選股以過去 120 根還原日 K（OHLCV + 成交金額）推論未來 7 個交易日收盤走勢（5 路徑平均）。
  - Kronos 預測 > 0%：4 年勝率 55.1%、PF 1.88（純樣本外勝率 60.3%、PF 3.00）。
  - Kronos 預測 >= +1.0%：4 年勝率 57.5%、PF 2.06（純樣本外勝率 65.2%、PF 3.11）。

防呆降級設計：
  - 若環境尚未安裝 torch／kronos 套件，或 Hugging Face 暫時連線異常，自動回傳空字典並印出警告，
    絕不中斷每日 07:30 短線早報寄送流程。
"""

import datetime
import os
import time
import warnings

import numpy as np
import pandas as pd

import tw_calendar as twcal

TOKENIZER_ID = "NeoQuasar/Kronos-Tokenizer-2k"
MODEL_ID = "NeoQuasar/Kronos-mini"


def _future_tw_timestamps(last_date: pd.Timestamp, pred_len: int) -> pd.Series:
    """產生未來 pred_len 個台灣股市真實交易日時間戳（自動略過週末與國定休市日）"""
    cur = last_date.date()
    out: list[pd.Timestamp] = []
    while len(out) < pred_len:
        cur += datetime.timedelta(days=1)
        if twcal.is_tw_trading_day(cur):
            out.append(pd.Timestamp(cur))
    return pd.Series(out)


def _format_badge(pred_ret_7d: float) -> tuple[str, str]:
    """依 4 年台股實證分界標示 AI 共振強度與色彩代碼"""
    if pred_ret_7d >= 1.0:
        return "🤖 AI強看漲共振", "#be123c"
    if pred_ret_7d > 0.0:
        return "🤖 AI看漲共振", "#dc2626"
    if pred_ret_7d >= -2.5:
        return "⚖️ AI中性震盪", "#475569"
    return "⚠️ AI短線偏保守", "#15803d"


def score_short_term_candidates(
    ohlcv_by_code: dict[str, pd.DataFrame],
    lookback: int = 120,
    pred_len: int = 7,
    sample_count: int = 5,
    temperature: float = 0.8,
    top_p: float = 0.9,
    seed: int = 42,
) -> tuple[dict[str, dict], str]:
    """對短線候選股執行 Kronos-mini 未來 7 個交易日批次推論。

    回傳：
      (scores_map, status_note)
      scores_map[code] = {
          "pred_ret_7d": float,
          "pred_max_up_7d": float,
          "pred_end_price": float,
          "badge": str,
          "color": str,
          "bonus": float,
      }
    """
    if not ohlcv_by_code:
        return {}, "無候選標的"

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")

    try:
        import torch

        from kronos_model import Kronos, KronosPredictor, KronosTokenizer
    except Exception as e:
        print(f"提示：未啟用 Kronos-mini（缺少相依套件或載入失敗：{e}），自動降級為純規則模式。")
        return {}, "未啟用（優雅降級）"

    # 整理有效候選資料（必須同長度才能一次批次推論；若歷史不足 lookback 則依最短序列自動縮短至 >= 60）
    valid_codes: list[str] = []
    min_len = lookback
    for code, df in ohlcv_by_code.items():
        if df is None or len(df) < 60:
            continue
        min_len = min(min_len, len(df))
        valid_codes.append(code)

    if not valid_codes:
        return {}, "歷史 K 線不足"

    eff_lookback = max(60, min(lookback, min_len))
    df_list: list[pd.DataFrame] = []
    x_ts_list: list[pd.Series] = []
    y_ts_list: list[pd.Series] = []
    last_closes: list[float] = []
    kept_codes: list[str] = []

    for code in valid_codes:
        sub = ohlcv_by_code[code].tail(eff_lookback).copy()
        c = sub["Close"].astype(float).values
        o = sub["Open"].fillna(sub["Close"]).astype(float).values
        h = sub["High"].fillna(sub["Close"]).astype(float).values
        low = sub["Low"].fillna(sub["Close"]).astype(float).values
        v = sub["Volume"].fillna(0.0).astype(float).values
        if not (np.all(np.isfinite(c)) and np.all(c > 0) and np.all(np.isfinite(o)) and np.all(np.isfinite(h)) and np.all(np.isfinite(low))):
            continue
        v = np.where(np.isfinite(v) & (v >= 0), v, 0.0)
        amt = c * v

        kdf = pd.DataFrame(
            {
                "open": o,
                "high": h,
                "low": low,
                "close": c,
                "volume": v,
                "amount": amt,
            }
        )
        x_ts = pd.Series(pd.to_datetime(sub.index)).reset_index(drop=True)
        y_ts = _future_tw_timestamps(pd.Timestamp(sub.index[-1]), pred_len)

        df_list.append(kdf)
        x_ts_list.append(x_ts)
        y_ts_list.append(y_ts)
        last_closes.append(float(c[-1]))
        kept_codes.append(code)

    if not kept_codes:
        return {}, "無有效 OHLCV 序列"

    try:
        t0 = time.time()
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID)
        model = Kronos.from_pretrained(MODEL_ID)
        tokenizer.eval()
        model.eval()
        predictor = KronosPredictor(model, tokenizer, device=device, max_context=512)

        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        pred_dfs = predictor.predict_batch(
            df_list=df_list,
            x_timestamp_list=x_ts_list,
            y_timestamp_list=y_ts_list,
            pred_len=pred_len,
            T=temperature,
            top_p=top_p,
            sample_count=sample_count,
            verbose=False,
        )

        out: dict[str, dict] = {}
        for code, last_c, p_df in zip(kept_codes, last_closes, pred_dfs, strict=False):
            end_c = float(p_df["close"].iloc[-1])
            max_h = float(p_df["high"].max())
            pred_ret = (end_c / last_c - 1.0) * 100.0
            pred_max_up = (max_h / last_c - 1.0) * 100.0
            badge, color = _format_badge(pred_ret)

            # 依 4 年台股無前視回測結果給予排序加減分與動態倉位倍率：
            #   >= +1%：PF 2.06 / 純樣本外 PF 3.11 → 重點加分 +16、預算 1.25x（25,000 元）
            #   >  0% ：PF 1.88 / 純樣本外 PF 3.00 → 看漲加分 +10、預算 1.00x（20,000 元）
            #   -5%~0%：中性 → 0 分、預算 1.00x（20,000 元）
            #   < -5% ：短線明顯乖離偏保守 → 溫和扣分 -8、降為半倉試單 0.50x（10,000 元）
            if pred_ret >= 1.0:
                bonus = 16.0
                budget_mult = 1.25
                tier_label = "重點 1.25x"
            elif pred_ret > 0.0:
                bonus = 10.0
                budget_mult = 1.00
                tier_label = "標準 1.0x"
            elif pred_ret >= -5.0:
                bonus = 0.0
                budget_mult = 1.00
                tier_label = "標準 1.0x"
            else:
                bonus = -8.0
                budget_mult = 0.50
                tier_label = "半倉試單 0.5x"

            out[code] = {
                "pred_ret_7d": round(pred_ret, 2),
                "pred_max_up_7d": round(pred_max_up, 2),
                "pred_end_price": round(end_c, 2),
                "badge": badge,
                "color": color,
                "bonus": bonus,
                "budget_mult": budget_mult,
                "tier_label": tier_label,
            }

        elapsed = time.time() - t0
        status_note = f"Kronos-mini ({device.upper()}, {len(out)}檔 / {elapsed:.1f}s)"
        print(f"Kronos-mini 7 日 AI 推論完成：{status_note}")
        return out, status_note
    except Exception as exc:  # noqa: BLE001
        from core.health import record_data_issue
        from core.logging_utils import get_logger

        get_logger("kronos_scorer").warning("Kronos-mini 推論失敗，降級純規則模式：%s", exc)
        record_data_issue(
            "Kronos-mini AI 推論",
            f"推論執行失敗（已降級純規則模式）：{exc}",
            severity="warning",
            impact="報表 AI 7日預測與共振加權欄位顯示 —",
        )
        return {}, "推論失敗（已優雅降級）"
