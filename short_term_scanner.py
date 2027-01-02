"""台股 1～10 日零股短線波段雷達主程式（short_term_scanner.py｜v4.0 風險調整品質動能＋放寬停損利版）。

架構分工：
  - 外部資料與快取／健康度追蹤：core/data.py、core/health.py
  - 短線市場閘門、W2/M2 訊號、二次防雷與資金正規化：core/short_term_signals.py
  - HTML 盤前早報渲染（含資料缺漏與前置排程異常警示橫幅）：core/short_term_report.py
"""
from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import ai_stock_agent as agent_mod
import kronos_scorer as kronos_mod
import tw_calendar as twcal
from core.config import BASE_DIR, load_dotenv_file, now_tw, roc_to_iso
from core.data import (
    audit_short_term_chips_finmind,
    fetch_finmind_dataset,
    fetch_json,
    fetch_ohlcv_batch,
    fetch_ohlcv_retry,
    fetch_tdcc_major_holders,
    fetch_upcoming_exdiv,
    load_market_data,
    sync_0050_with_finmind,
)
from core.health import load_workflow_step_warnings, record_data_issue, reset_health_tracker
from core.logging_utils import get_logger
from core.short_term_report import render_short_term_html_report
from core.short_term_signals import (
    apply_secondary_filters_and_select,
    compute_night_buy_shift,
    evaluate_overnight_risk,
    evaluate_short_term_market_gate,
    evaluate_single_stock_signal,
    filter_relevant_news,
    summarize_macro_ticker,
    sync_stock_tail_with_today,
)

logger = get_logger("short_term_scanner")

UNIT_BUDGET = 25000              # 單筆短線零股建議投入：25,000 元（4 檔滿倉 = 10 萬元）
MAX_PICKS = 4                    # 穩定補滿 4 檔正期望標的（W2 -> M2 梯隊遞補，相關係數 <= 0.70 去重）
ROLLOVER_RANK_N = 10             # v4.0：第 10 日到期若仍在合格前 10 名且大盤開放，免摩擦展期續抱
POOL_SIZE = 200                  # 真總市值前 200 大高流動性龍頭
MIN_AVG_VAL_20 = 150_000_000     # 20 日均成交額 >= 1.5 億元（確保零股盤中好成交）
CLOSE_SL_PCT = 0.10              # v4.0 放寬：收盤跌破 -10% 觸發，隔日開盤硬停損
TP_REF_PCT = 0.16                # v4.0 放寬：目標參考停利 +16%
TRAIL_ARM_PCT = 0.12             # v4.0 移動停利啟動門檻：收盤帳面獲利達 +12%
TRAIL_DROP_PCT = 0.06            # v4.0 移動停利回撤門檻：自進場後收盤高點回撤 >= 6% 隔日開盤鎖利
HOLD_TRADING_DAYS = 10           # v4.0：滿 10 個交易日時間停損（不在 Top 10 續榜才結清）
MAX_SHORT_CORR = 0.70            # 短線族群分散：60 日日報酬相關係數上限 0.70

NIGHT_TX_SHOCK_PCT = -1.5        # 台指期夜盤跌幅達 -1.5% 觸發隔夜警戒
US_TECH_SHOCK_PCT = -2.5         # 費半或台積電 ADR 單日跌幅達 -2.5% 觸發隔夜警戒
NIGHT_GAP_WARN_PCT = 1.5         # 台指期夜盤大漲 >= +1.5% 提醒開盤防跳空追高
DEFENSE_VOL10_PCT = 18.0         # 0050 近 10 日年化波動率 >= 18%（未達 25%）觸發兩段式防禦半倉
HIGH_VOL10_GATE_PCT = 25.0       # 0050 近 10 日年化波動率 >= 25% 觸發高波防雷

__all__ = [
    "BASE_DIR",
    "UNIT_BUDGET",
    "MAX_PICKS",
    "ROLLOVER_RANK_N",
    "POOL_SIZE",
    "MIN_AVG_VAL_20",
    "CLOSE_SL_PCT",
    "TP_REF_PCT",
    "TRAIL_ARM_PCT",
    "TRAIL_DROP_PCT",
    "HOLD_TRADING_DAYS",
    "MAX_SHORT_CORR",
    "NIGHT_TX_SHOCK_PCT",
    "US_TECH_SHOCK_PCT",
    "NIGHT_GAP_WARN_PCT",
    "DEFENSE_VOL10_PCT",
    "HIGH_VOL10_GATE_PCT",
    "_parse_roc_yyyymmdd",
    "fetch_upcoming_exdiv_map",
    "compute_night_buy_shift",
    "filter_relevant_news",
    "sync_stock_tail_with_today",
    "fetch_tx_futures_all",
    "fetch_overnight_context",
    "run_short_term_scanner",
]


def _parse_roc_yyyymmdd(raw: str) -> str | None:
    """將民國 7 碼日期轉為西元 'YYYY-MM-DD'（委派 core.config.roc_to_iso）。"""
    res = roc_to_iso(raw)
    return res or None


def fetch_upcoming_exdiv_map(start_date: datetime.date, end_date_str: str) -> dict[str, str]:
    """抓取 TWSE 與 TPEx 未來 7 交易日內除權息預告（統一委派 core.data.fetch_upcoming_exdiv）。"""
    return fetch_upcoming_exdiv(start_date, end_date_str)


def fetch_tx_futures_all() -> dict[str, Any]:
    """抓取台指期全（近月合約一般日盤 ＋ 最新盤後夜盤），優先使用 FinMind，並以 TAIFEX OpenAPI 互補。"""
    info: dict[str, Any] = {
        "contract": "—",
        "day": None,
        "night": None,
        "source": "無法取得",
    }

    try:
        start_s = (datetime.date.today() - datetime.timedelta(days=10)).strftime("%Y-%m-%d")
        rows = fetch_finmind_dataset("TaiwanFuturesDaily", "TX", start_s)
        valid = [
            r
            for r in rows
            if re.fullmatch(r"\d{6}", str(r.get("contract_date", "")).strip())
            and (pd.to_numeric(r.get("close"), errors="coerce") or 0) > 0
        ]
        if valid:
            latest_dt = max(str(r["date"]) for r in valid)
            latest_rows = [r for r in valid if str(r["date"]) == latest_dt]
            near_contract = min(str(r["contract_date"]).strip() for r in latest_rows)
            info["contract"] = near_contract
            info["source"] = "FinMind"

            def _extract_session(sess_name: str) -> dict[str, Any] | None:
                cand = [
                    r for r in valid
                    if str(r["contract_date"]).strip() == near_contract and r.get("trading_session") == sess_name
                ]
                if not cand:
                    return None
                cand.sort(key=lambda x: str(x["date"]))
                last = cand[-1]
                return {
                    "date": str(last["date"]),
                    "close": float(last["close"]),
                    "chg": float(pd.to_numeric(last.get("spread"), errors="coerce") or 0.0),
                    "pct": float(pd.to_numeric(last.get("spread_per"), errors="coerce") or 0.0),
                }

            info["day"] = _extract_session("position")
            info["night"] = _extract_session("after_market")
    except Exception as exc:  # noqa: BLE001
        logger.warning("FinMind 台指期資料讀取失敗，嘗試 TAIFEX 備援：%s", exc)

    if info["day"] is None or info["night"] is None:
        try:
            raw_list = fetch_json("https://openapi.taifex.com.tw/v1/DailyMarketReportFut", retries=2, delay=1.5)
            tx_rows = [
                x for x in raw_list
                if x.get("Contract") == "TX"
                and re.fullmatch(r"\d{6}", str(x.get("ContractMonth(Week)", "")).strip())
                and (pd.to_numeric(x.get("Last"), errors="coerce") or 0) > 0
            ]
            if tx_rows:
                near_c = min(str(x["ContractMonth(Week)"]).strip() for x in tx_rows)
                if info["contract"] == "—":
                    info["contract"] = near_c
                if info["source"] == "無法取得":
                    info["source"] = "TAIFEX"
                for x in tx_rows:
                    if str(x["ContractMonth(Week)"]).strip() != near_c:
                        continue
                    dt_raw = str(x.get("Date", "")).strip()
                    dt_fmt = f"{dt_raw[:4]}-{dt_raw[4:6]}-{dt_raw[6:8]}" if len(dt_raw) == 8 else dt_raw
                    last_v = float(pd.to_numeric(x.get("Last"), errors="coerce"))
                    chg_v = float(pd.to_numeric(x.get("Change"), errors="coerce") or 0.0)
                    pct_raw = str(x.get("%", "")).replace("%", "").replace("+", "").strip()
                    pct_v = (
                        float(pd.to_numeric(pct_raw, errors="coerce"))
                        if pct_raw
                        else ((chg_v / (last_v - chg_v) * 100.0) if (last_v - chg_v) > 0 else 0.0)
                    )
                    rec = {"date": dt_fmt, "close": last_v, "chg": chg_v, "pct": round(pct_v, 2)}
                    if x.get("TradingSession") == "一般" and info["day"] is None:
                        info["day"] = rec
                    elif x.get("TradingSession") == "盤後" and info["night"] is None:
                        info["night"] = rec
        except Exception as exc:  # noqa: BLE001
            logger.warning("TAIFEX 台指期 OpenAPI 讀取失敗：%s", exc)

    if info["day"] is None and info["night"] is None:
        record_data_issue(
            "台指期夜盤／日盤",
            "FinMind 與 TAIFEX 皆無法取得台指期資料",
            severity="warning",
            impact="隔夜防接刀與夜盤買進區間微調未生效",
        )
    return info


def fetch_overnight_context() -> dict[str, Any]:
    """整合台指期全（日盤＋夜盤）、費城半導體（^SOX）、台積電 ADR（TSM）與 VIX 隔夜風險判讀。"""
    tx_info = fetch_tx_futures_all()
    macro_map = fetch_ohlcv_batch(["^SOX", "TSM", "^VIX"], period="6mo", max_workers=3)
    sox = summarize_macro_ticker(macro_map.get("^SOX"))
    tsm = summarize_macro_ticker(macro_map.get("TSM"))
    vix = summarize_macro_ticker(macro_map.get("^VIX"))

    missing_macro = [k for k, v in (("^SOX", sox), ("TSM", tsm), ("^VIX", vix)) if v is None]
    if missing_macro:
        record_data_issue(
            "美股隔夜風控指標",
            f"無法取得隔夜指標：{', '.join(missing_macro)}",
            severity="warning",
            impact="部分美股急殺隔夜降溫條件無法判定",
        )

    return evaluate_overnight_risk(
        tx_info,
        sox,
        tsm,
        vix,
        night_tx_shock_pct=NIGHT_TX_SHOCK_PCT,
        us_tech_shock_pct=US_TECH_SHOCK_PCT,
        night_gap_warn_pct=NIGHT_GAP_WARN_PCT,
    )


def run_short_term_scanner(output_dir: str = ".") -> dict[str, Any]:
    """執行盤前 1～10 日零股短線狙擊掃描（整合 0050 ＋ 台指期全 ＋ 費半／TSM 隔夜風控）。"""
    load_dotenv_file()
    tracker = reset_health_tracker()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    load_workflow_step_warnings(out_path, tracker=tracker)

    logger.info("1/5 讀取全市場真總市值、5 日投信籌碼與官方注意／處置公告...")
    market_info = load_market_data()
    all_stocks = market_info["all_stocks"]
    latest_twse_date = market_info["latest_twse_date"]

    logger.info("2/5 讀取台指期全（日盤＋夜盤）、費城半導體（^SOX）、台積電 ADR（TSM）與 VIX...")
    overnight = fetch_overnight_context()

    logger.info("3/5 檢查 0050 短線風險閘門（含 FinMind 最新交易日補齊）...")
    df0050 = fetch_ohlcv_retry("0050.TW", period="1y")
    df0050, source_0050 = sync_0050_with_finmind(df0050)
    gate = evaluate_short_term_market_gate(
        df0050,
        overnight,
        unit_budget=UNIT_BUDGET,
        max_picks=MAX_PICKS,
        defense_vol10_pct=DEFENSE_VOL10_PCT,
        high_vol10_gate_pct=HIGH_VOL10_GATE_PCT,
    )

    pool = all_stocks[
        (~all_stocks["IsPunish"])
        & (all_stocks["Close"] >= 20) & (all_stocks["Close"] <= 1500)
        & (all_stocks["TradeValue"] >= 80_000_000)
    ].copy()
    if pool["MarketCapBillion"].notna().sum() >= POOL_SIZE:
        pool = pool.sort_values("MarketCapBillion", ascending=False).head(POOL_SIZE)
    else:
        pool = pool.sort_values("TradeValue", ascending=False).head(POOL_SIZE)

    logger.info("4/5 掃描真市值前 %d 大龍頭股之 v4.0 風險調整 Skip-5 品質動能訊號...", len(pool))
    ticker_map = {str(r["Code"]): f"{r['Code']}{r['Suffix']}" for _, r in pool.iterrows()}
    ohlcv_map = fetch_ohlcv_batch(list(ticker_map.values()), period="1y", max_workers=8)

    night_shift, night_shift_label = compute_night_buy_shift(overnight)
    returns_map: dict[str, pd.Series] = {}
    cand_ohlcv_map: dict[str, pd.DataFrame] = {}
    signals: list[dict[str, Any]] = []
    skipped_foreign_dump = 0

    for _, r in pool.iterrows():
        code = str(r["Code"])
        tk = ticker_map[code]
        df = ohlcv_map.get(tk)
        if df is None or len(df) < 65:
            continue
        q_dt = str(r.get("QuoteDate", "") or latest_twse_date)
        df = sync_stock_tail_with_today(
            df,
            q_dt,
            float(r["Close"]),
            float(r["TradeVolume"]),
            open_px=float(r["Open"]) if pd.notna(r.get("Open")) else np.nan,
            high_px=float(r["High"]) if pd.notna(r.get("High")) else np.nan,
            low_px=float(r["Low"]) if pd.notna(r.get("Low")) else np.nan,
        )
        sig, skip_reason = evaluate_single_stock_signal(
            r,
            df,
            mom60_0050=float(gate["mom60_0050"]),
            night_shift=night_shift,
            night_shift_label=night_shift_label,
            active_budget=int(gate["active_budget"]),
            watch_only=bool(gate["watch_only"]),
            min_avg_val_20=MIN_AVG_VAL_20,
            close_sl_pct=CLOSE_SL_PCT,
            tp_ref_pct=TP_REF_PCT,
        )
        if skip_reason == "foreign_dump":
            skipped_foreign_dump += 1
        elif sig is not None:
            returns_map[code] = df["Close"].pct_change().dropna().tail(60)
            cand_ohlcv_map[code] = df.copy()
            signals.append(sig)

    signals.sort(key=lambda x: float(x["_score"]), reverse=True)
    final_picks: list[dict[str, Any]] = []
    skipped_corr = 0
    skipped_daytrade = 0
    skipped_lendfee = 0
    tdcc_date = ""
    kronos_status = "未啟用"
    today_tw = now_tw().date()
    deadline_str = twcal.add_tw_trading_days(today_tw, HOLD_TRADING_DAYS - 1)
    rollover_top10_codes: list[str] = []

    if signals:
        logger.info("5/5 初篩出 %d 檔候選訊號（已排除土洋對作 %d 檔），對前 28 檔執行二次防雷與 AI 評估...", len(signals), skipped_foreign_dump)
        top_for_eval = signals[:28]
        top_codes = [str(s["代號"]) for s in top_for_eval]
        kronos_input = {str(s["代號"]): cand_ohlcv_map[str(s["代號"])] for s in top_for_eval if str(s["代號"]) in cand_ohlcv_map}
        kronos_map, kronos_status = kronos_mod.score_short_term_candidates(
            kronos_input,
            lookback=120,
            pred_len=HOLD_TRADING_DAYS,
            sample_count=5,
        )
        st_chips_map = audit_short_term_chips_finmind(top_codes, cand_ohlcv_map)
        tdcc_map, tdcc_date = fetch_tdcc_major_holders()
        exdiv_map = fetch_upcoming_exdiv_map(today_tw, deadline_str)

        sel = apply_secondary_filters_and_select(
            top_for_eval,
            returns_map,
            kronos_map=kronos_map,
            st_chips_map=st_chips_map,
            tdcc_map=tdcc_map,
            exdiv_map=exdiv_map,
            active_budget=int(gate["active_budget"]),
            watch_only=bool(gate["watch_only"]),
            defense_half_mode=bool(gate["defense_half_mode"]),
            deadline_str=deadline_str,
            max_picks=MAX_PICKS,
            rollover_rank_n=ROLLOVER_RANK_N,
            max_short_corr=MAX_SHORT_CORR,
            close_sl_pct=CLOSE_SL_PCT,
            news_fetcher=lambda c, n: agent_mod.fetch_google_news_rss(c, n, limit=6, days=7),
        )
        final_picks = sel["final_picks"]
        rollover_top10_codes = sel["rollover_top10_codes"]
        skipped_corr = int(sel["skipped_corr"])
        skipped_daytrade = int(sel["skipped_daytrade"])
        skipped_lendfee = int(sel["skipped_lendfee"])

    csv_records = [{k: v for k, v in item.items() if not k.startswith("_")} for item in final_picks]
    picks_df = pd.DataFrame(csv_records)

    current_tw = now_tw()
    today_date_str = current_tw.strftime("%Y-%m-%d")
    run_ts = current_tw.strftime("%Y-%m-%d %H:%M (台北時間)")

    html_doc, cards = render_short_term_html_report(
        final_picks=final_picks,
        overnight=overnight,
        gate=gate,
        source_0050=source_0050,
        latest_twse_date=latest_twse_date,
        kronos_status=kronos_status,
        night_shift_label=night_shift_label,
        skipped_foreign_dump=skipped_foreign_dump,
        skipped_daytrade=skipped_daytrade,
        skipped_lendfee=skipped_lendfee,
        skipped_corr=skipped_corr,
        today_date_str=today_date_str,
        run_ts=run_ts,
        out_path=out_path,
        max_picks=MAX_PICKS,
        health_issues=tracker.issues(),
    )

    print(f"\n=== 【{gate['latest_0050_date']}台股短期】 ===")
    print(f"大盤閘門：{gate['gate_title']}")
    print(f"隔夜關鍵：台指期全 {cards['tx'][1]} ｜ 費半 {cards['sox'][1]} ｜ TSM ADR {cards['tsm'][1]} ｜ {cards['vix'][1]}")
    if picks_df.empty:
        print("今日無符合嚴格短線條件之標的，嚴守空手紀律不硬買。")
    else:
        print(
            picks_df[
                ["訊號類型", "代號", "名稱", "前日收盤", "可買進區間", "停利點", "收盤硬停損(-10%)", "Kronos 7日預測(%)", "前日當沖比(%)", "5日借券費率(%)", "400張大戶(%)", "倉位層級"]
            ].to_string(index=False)
        )

    csv_path = out_path / "short_term_picks.csv"
    json_path = out_path / "short_term_summary.json"
    html_path = out_path / "short_term_report.html"

    picks_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    if not picks_df.empty and gate["latest_0050_date"]:
        hist_dir = out_path / "history_short"
        hist_dir.mkdir(parents=True, exist_ok=True)
        hist_file = hist_dir / f"short_picks_{gate['latest_0050_date']}.csv"
        if not hist_file.exists():
            picks_df.to_csv(hist_file, index=False, encoding="utf-8-sig")

    html_path.write_text(html_doc, encoding="utf-8")

    health_summary = tracker.summary_dict()
    payload = {
        "generated_at_tw": current_tw.strftime("%Y-%m-%d %H:%M:%S"),
        "latest_0050_date": gate["latest_0050_date"],
        "latest_twse_date": latest_twse_date,
        "market_mode": gate["market_mode"],
        "watch_only": gate["watch_only"],
        "vol10_ann_pct": gate["vol10_0_pct"],
        "high_vol_guard": gate["high_vol_guard"],
        "gate_title": gate["gate_title"],
        "kronos_status": kronos_status,
        "tdcc_date": tdcc_date or "未取得",
        "skipped_daytrade": skipped_daytrade,
        "skipped_lendfee": skipped_lendfee,
        "data_health": health_summary,
        "has_data_warnings": health_summary["total_issues"] > 0,
        "overnight": overnight,
        "signal_count": len(csv_records),
        "has_active_signals": (len(csv_records) > 0 and not gate["watch_only"]),
        "rollover_top10_codes": rollover_top10_codes,
        "signals": csv_records,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已匯出：{csv_path.name}、{json_path.name} 與 {html_path.name}")
    return payload


if __name__ == "__main__":
    run_short_term_scanner()
