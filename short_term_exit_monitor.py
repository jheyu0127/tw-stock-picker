"""台股 1～7 天零股短線 — 盤後出場警報雷達 ＋ 歷史短線訊號真實對帳（short_term_exit_monitor.py）。

功能一：真實短線持股盤後監控（讀取 short_term_holdings.csv）
  - 每個交易日收盤後（14:35）自動以 TWSE／TPEx 官方最新收盤價（＋ FinMind 備援）檢查每一筆持股：
      1. 🛑 破收盤硬停損（預設買進均價 -7% 或自訂收盤硬停損價）→ 建議明早開盤果斷出場
      2. 🎯 達目標停利點（預設買進均價 +8% 或自訂停利點）→ 建議獲利了結或分批鎖利
      3. ⏰ 滿 7 個台灣真實交易日（自動排除國定休市日）→ 依時間停損紀律結清換資金
      4. ✅ 續抱觀察（顯示即時未實現損益與剩餘交易日）
  - 匯出 short_term_exit_report.html 與 short_term_exit_summary.json（has_urgent_alerts 控制靜音發信）。

功能二：history_short/ 歷史短線訊號真實勝率對帳
  - 自動掃描 history_short/short_picks_YYYY-MM-DD.csv，追蹤過去發出的短線訊號在 T+1 開盤進場、
    收盤 -7% 停損、滿 7 交易日出場（含 5.5 折手續費＋0.3% 稅）之真實勝率與累計損益。

使用方式：
  .\.venv\Scripts\python.exe short_term_exit_monitor.py
"""

import datetime
import glob
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import free_tw_all_picker as picker
import tw_calendar as twcal
from core.config import roc_to_iso as _roc_to_iso
from core.validation import purge_overlapping_signals

BASE_DIR = Path(__file__).resolve().parent
HOLDINGS_FILE = BASE_DIR / "short_term_holdings.csv"
HISTORY_SHORT_DIR = BASE_DIR / "history_short"

DEFAULT_SL_PCT = 0.10            # v4.0 放寬：收盤跌破 -10% 觸發，隔日開盤硬停損
DEFAULT_TP_PCT = 0.16            # v4.0 放寬：參考停利目標 +16%（不提前截斷大波段）
TRAIL_ARM_PCT = 0.12             # v4.0 移動停利啟動門檻：進場後「收盤價」曾漲逾 +12%
TRAIL_DROP_PCT = 0.06            # v4.0 移動停利回撤門檻：自收盤高點回撤 >= 6% 隔日開盤鎖利
BEAR_0050_MA60_BUF = 0.985       # v4.0 大盤保護：0050 跌破季線 -1.5% 緩衝帶時觸發防禦出場
MAX_HOLD_DAYS = 10               # v4.0：滿 10 個交易日時間停損（配合 Top-10 續榜展期）
SLIPPAGE_ONE_WAY = 0.0020        # 盤中零股保守單邊滑價 0.20%（供歷史訊號誠實對帳）
FEE_DISCOUNT = 0.55
BUY_FEE = 0.001425 * FEE_DISCOUNT
SELL_FEE = 0.001425 * FEE_DISCOUNT
STOCK_TAX = 0.003


def fetch_latest_official_closes() -> dict[str, tuple[float, str, str]]:
    """併發取得上市（TWSE MI_INDEX 優先）與上櫃（TPEx）官方收盤價對照表 {code: (close, market, date_str)}"""
    prices: dict[str, tuple[float, str, str]] = {}

    def _get_twse():
        return picker.fetch_twse_latest_daily_quotes()

    def _get_tpex():
        return picker.fetch_json("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes", retries=2, delay=1.0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_twse = pool.submit(_get_twse)
        f_tpex = pool.submit(_get_tpex)
        try:
            twse_df, twse_dt, _ = f_twse.result()
            for _, r in twse_df.iterrows():
                code = str(r.get("Code", "")).strip()
                px = float(r.get("Close", 0.0))
                if code and np.isfinite(px) and px > 0:
                    prices[code] = (px, "上市", twse_dt)
        except Exception as e:
            print(f"警告：TWSE 最新收盤價取得失敗 -> {e}")

        try:
            for r in f_tpex.result():
                code = str(r.get("SecuritiesCompanyCode") or r.get("Code") or "").strip()
                px = pd.to_numeric(str(r.get("Close") or r.get("ClosingPrice") or "").replace(",", ""), errors="coerce")
                dt_s = _roc_to_iso(r.get("Date", ""))
                if code and pd.notna(px) and float(px) > 0:
                    prices[code] = (float(px), "上櫃", dt_s)
        except Exception as e:
            print(f"警告：TPEx 最新收盤價取得失敗 -> {e}")

    return prices


def fetch_holdings_ohlcv_stats(
    holdings_df: pd.DataFrame,
    official_prices: dict[str, tuple[float, str, str]],
) -> tuple[dict[str, float], dict[str, tuple[float, str]]]:
    """一次抓取持股近 1 個月還原 OHLCV：回傳 (進場後最高價對照表, 最新收盤與日期對照表)。

    由於 TWSE OpenAPI STOCK_DAY_ALL 常於盤後數小時（傍晚）才換日，
    14:35 盤後檢核必須比對 Yahoo v8 與 FinMind 日期，一律採用「日期最新」的真實收盤價！
    """
    tickers_needed: dict[str, str] = {}
    for _, r in holdings_df.iterrows():
        code = str(r.get("代號", "")).strip()
        if not code or code.lower() == "nan":
            continue
        mkt = str(r.get("市場", "")).strip()
        if (not mkt or mkt.lower() == "nan") and code in official_prices:
            mkt = official_prices[code][1]
        tk = f"{code}.TWO" if mkt == "上櫃" else f"{code}.TW"
        tickers_needed[code] = tk

    if not tickers_needed:
        return {}, {}

    ohlcv_map = picker.fetch_ohlcv_batch(sorted(set(tickers_needed.values())), period="1mo", max_workers=4)
    peaks: dict[str, float] = {}
    latest_map: dict[str, tuple[float, str]] = {}
    for _, r in holdings_df.iterrows():
        code = str(r.get("代號", "")).strip()
        entry_str = str(r.get("進場日", "")).strip()
        tk = tickers_needed.get(code)
        df_px = ohlcv_map.get(tk) if tk else None
        if df_px is None or df_px.empty:
            continue
        last_dt = df_px.index[-1].strftime("%Y-%m-%d")
        last_cl = float(df_px["Close"].iloc[-1])
        if np.isfinite(last_cl) and last_cl > 0:
            latest_map[code] = (last_cl, last_dt)
        try:
            entry_ts = pd.to_datetime(entry_str)
            sub = df_px[df_px.index >= entry_ts]
            if not sub.empty:
                # 對齊 v4.0 回測：採用進場後「收盤價」高點計算移動停利，避免盤中上影線誤觸
                hi = float(sub["Close"].max())
                if np.isfinite(hi) and hi > 0:
                    peaks[code] = hi
        except Exception:
            continue
    return peaks, latest_map


def check_0050_bear_guard() -> tuple[bool, str]:
    """檢查 0050 是否跌破季線 -1.5% 緩衝帶（v4.0 大盤防禦出場保護）。"""
    try:
        df0 = picker.fetch_ohlcv_retry("0050.TW", period="6mo")
        if df0 is None or len(df0) < 60:
            return False, ""
        df0, _ = picker.sync_0050_with_finmind(df0)
        c0 = df0["Close"]
        p0 = float(c0.iloc[-1])
        ma60 = float(c0.tail(60).mean())
        if np.isfinite(p0) and np.isfinite(ma60) and p0 < ma60 * BEAR_0050_MA60_BUF:
            return True, f"0050 收盤 {p0:.2f} 跌破季線 {ma60:.2f}（-1.5% 緩衝 {ma60 * BEAR_0050_MA60_BUF:.2f}）"
    except Exception:
        pass
    return False, ""


def load_latest_radar_top4() -> tuple[set[str], bool]:
    """讀取最新合格續榜代號（v4.0 優先讀取 Top-10 續榜緩衝 rollover_top10_codes，退回 Top-4）與大盤開放狀態。"""
    sum_path = BASE_DIR / "short_term_summary.json"
    if sum_path.exists():
        try:
            data = json.loads(sum_path.read_text(encoding="utf-8"))
            gate_open = not bool(data.get("watch_only", True))
            roll_codes = {str(c).strip() for c in data.get("rollover_top10_codes", []) if str(c).strip()}
            sig_codes = {str(item.get("代號", "")).strip() for item in data.get("signals", []) if str(item.get("代號", "")).strip()}
            return (roll_codes | sig_codes), gate_open
        except Exception:
            pass

    if HISTORY_SHORT_DIR.exists():
        hist_files = sorted(glob.glob(str(HISTORY_SHORT_DIR / "short_picks_*.csv")))
        if hist_files:
            try:
                df_h = pd.read_csv(hist_files[-1], dtype={"代號": str})
                if not df_h.empty and "代號" in df_h.columns:
                    codes = {str(x).strip() for x in df_h["代號"].dropna() if str(x).strip()}
                    # 若倉位層級含「觀察」或所有建議零股股數皆為 0，判定為空頭觀察模式（非多頭開放）
                    tier_col = df_h["倉位層級"].astype(str) if "倉位層級" in df_h.columns else pd.Series(dtype=str)
                    sh_col = pd.to_numeric(df_h["建議零股股數"], errors="coerce").fillna(0) if "建議零股股數" in df_h.columns else pd.Series(dtype=float)
                    is_watch = (not tier_col.empty and tier_col.str.contains("觀察", na=False).all()) or (not sh_col.empty and (sh_col <= 0).all())
                    return codes, (not is_watch)
            except Exception:
                pass
    return set(), False


def monitor_active_holdings(
    holdings_path: Path,
    official_prices: dict[str, tuple],
    today_tw: datetime.date,
    peak_highs_override: dict[str, float] | None = None,
) -> tuple[list[dict], bool]:
    """檢查 short_term_holdings.csv 內每一檔真實持股是否觸及停損、停利、獲利保本或 7 日續榜展期／時間停損"""
    if not holdings_path.exists():
        return [], False

    try:
        df = pd.read_csv(holdings_path, dtype={"代號": str})
    except Exception as e:
        print(f"警告：讀取 {holdings_path.name} 失敗 -> {e}")
        return [], False

    if df.empty:
        return [], False

    if peak_highs_override is not None:
        peak_highs = peak_highs_override
        yahoo_latest: dict[str, tuple[float, str]] = {}
        bear_0050, bear_note = False, ""
    else:
        peak_highs, yahoo_latest = fetch_holdings_ohlcv_stats(df, official_prices)
        bear_0050, bear_note = check_0050_bear_guard()

    radar_top_codes, radar_gate_open = load_latest_radar_top4()

    records: list[dict] = []
    has_urgent = False

    for _, r in df.iterrows():
        code = str(r.get("代號", "")).strip()
        if not code or code.lower() == "nan":
            continue
        shares = float(pd.to_numeric(r.get("股數", 0), errors="coerce") or 0.0)
        cost_px = float(pd.to_numeric(r.get("買進均價", 0), errors="coerce") or 0.0)
        if shares <= 0 or cost_px <= 0:
            continue

        market = str(r.get("市場", "")).strip()
        name = str(r.get("名稱", code)).strip()
        entry_str = str(r.get("進場日", "")).strip()
        note = str(r.get("備註", "")).strip()
        if note.lower() == "nan":
            note = ""

        # 解析進場日並精準計算持有幾個真實台股交易日
        try:
            entry_dt = datetime.datetime.strptime(entry_str, "%Y-%m-%d").date()
            held_days = twcal.count_tw_trading_days(entry_dt, today_tw)
            auto_deadline = twcal.add_tw_trading_days(entry_dt, MAX_HOLD_DAYS - 1)
        except Exception:
            entry_dt = None
            held_days = 0
            auto_deadline = "—"

        deadline_str = str(r.get("時間停損日", "")).strip()
        if not deadline_str or deadline_str.lower() == "nan":
            deadline_str = auto_deadline

        tp_custom = pd.to_numeric(r.get("停利點"), errors="coerce")
        sl_custom = pd.to_numeric(r.get("收盤硬停損"), errors="coerce")
        tp_px = float(tp_custom) if pd.notna(tp_custom) and float(tp_custom) > 0 else picker.round_tw_tick(cost_px * (1.0 + DEFAULT_TP_PCT))
        sl_px = float(sl_custom) if pd.notna(sl_custom) and float(sl_custom) > 0 else picker.round_tw_tick(cost_px * (1.0 - DEFAULT_SL_PCT))

        # 多源日期比對取最新收盤價（TWSE/TPEx 官方 vs Yahoo v8 vs FinMind，嚴防 OpenAPI 盤後未換日）
        curr_px = np.nan
        px_date = ""
        today_iso = today_tw.strftime("%Y-%m-%d")

        if code in official_prices:
            tup = official_prices[code]
            curr_px = float(tup[0])
            auto_mkt = tup[1]
            px_date = tup[2] if len(tup) >= 3 else ""
            if not market or market.lower() == "nan":
                market = auto_mkt

        if code in yahoo_latest:
            y_px, y_dt = yahoo_latest[code]
            if (not np.isfinite(curr_px)) or (y_dt and (not px_date or y_dt > px_date)):
                curr_px = float(y_px)
                px_date = y_dt

        # 若仍缺價或資料日期落後今天（且非單元測試模式），向 FinMind 補查當日收盤價
        if peak_highs_override is None and ((not np.isfinite(curr_px)) or (px_date < today_iso)):
            fm_rows = picker.fetch_finmind_dataset(
                "TaiwanStockPrice",
                code,
                (today_tw - datetime.timedelta(days=10)).strftime("%Y-%m-%d"),
            )
            if fm_rows:
                fm_dt = str(fm_rows[-1].get("date", ""))
                fm_cl = pd.to_numeric(fm_rows[-1].get("close"), errors="coerce")
                if pd.notna(fm_cl) and float(fm_cl) > 0 and (not px_date or fm_dt >= px_date):
                    curr_px = float(fm_cl)
                    px_date = fm_dt

        if not (np.isfinite(curr_px) and curr_px > 0):
            records.append(
                {
                    "狀態": "⚠️ 無法取得報價",
                    "代號": code,
                    "名稱": name,
                    "股數": int(round(shares)),
                    "買進均價": round(cost_px, 2),
                    "最新收盤": "—",
                    "未實現損益(元)": "—",
                    "報酬率(%)": "—",
                    "停利點": tp_px,
                    "收盤硬停損": sl_px,
                    "已持有交易日": held_days,
                    "時間停損日": deadline_str,
                    "建議動作": "請手動確認當日收盤價",
                    "備註": note,
                    "urgent": False,
                }
            )
            continue

        # 估算扣除賣出稅費後的淨未實現損益與持有期間最高漲幅（供獲利保本檢核）
        cost_total = shares * cost_px * (1.0 + BUY_FEE)
        net_val = shares * curr_px * (1.0 - SELL_FEE - STOCK_TAX)
        pnl_twd = int(round(net_val - cost_total))
        ret_pct = round((net_val / cost_total - 1.0) * 100.0, 2)

        peak_cl = max(float(peak_highs.get(code, 0.0)), curr_px)
        peak_ret_pct = (peak_cl / cost_px - 1.0) * 100.0
        trail_armed = peak_cl >= cost_px * (1.0 + TRAIL_ARM_PCT)
        trail_stop_px = picker.round_tw_tick(peak_cl * (1.0 - TRAIL_DROP_PCT))

        urgent = False
        next_td = twcal.add_tw_trading_days(today_tw, 1)
        if curr_px <= sl_px:
            status = "🛑 破收盤硬停損"
            action = f"收盤 {curr_px:.2f} ≤ 停損價 {sl_px:.2f}（-10% 紀律），請於下個交易日（{next_td}）開盤果斷出場！"
            urgent = True
        elif bear_0050:
            status = "🐻 大盤破季線防禦出場"
            action = f"{bear_note}，依 v4.0 大盤防禦紀律建議於下個交易日（{next_td}）開盤結清短線部位保留現金！"
            urgent = True
        elif trail_armed and curr_px <= trail_stop_px:
            status = "🛡️ 觸發移動停利鎖利"
            action = f"進場後收盤高點曾達 {peak_cl:.2f}（+{peak_ret_pct:.1f}% ≥ +12%），今日收盤回撤逾 6% 至 {curr_px:.2f} ≤ {trail_stop_px:.2f}，建議於下個交易日（{next_td}）開盤鎖利出場！"
            urgent = True
        elif held_days >= MAX_HOLD_DAYS or (deadline_str != "—" and today_tw.strftime("%Y-%m-%d") >= deadline_str):
            if radar_gate_open and (code in radar_top_codes):
                new_dl = twcal.add_tw_trading_days(today_tw, MAX_HOLD_DAYS - 1)
                status = f"🔄 滿{MAX_HOLD_DAYS}日續榜展期"
                action = f"已持有 {held_days} 日，但標的仍在今日 Top 10 合格榜單且大盤開放！依 v4.0 紀律免雙重摩擦直接展期續抱（新到期日 {new_dl}）。"
                urgent = False
            else:
                status = f"⏰ 滿{MAX_HOLD_DAYS}日時間停損"
                action = f"已持有 {held_days} 個交易日（到期日 {deadline_str}）且跌出 Top 10 續榜，請於下個交易日（{next_td}）開盤結清換資金！"
                urgent = True
        elif curr_px >= tp_px:
            # v4.0：達 +16% 參考目標不再強制截斷右尾，改提示啟動移動停利或分批減碼
            status = "🎯 達參考停利（續抱追蹤）"
            action = f"收盤 {curr_px:.2f} ≥ 參考停利 {tp_px:.2f}（+{DEFAULT_TP_PCT*100:.0f}%），已啟動移動停利線 {trail_stop_px:.2f}（高點回撤 6% 才出場），可續抱讓獲利奔跑或分批鎖利。"
            urgent = False
        else:
            remain = max(0, MAX_HOLD_DAYS - held_days)
            status = "✅ 續抱觀察"
            tr_note = f"｜🛡️已啟動移動停利線 {trail_stop_px:.2f}（收盤高點 +{peak_ret_pct:.1f}%）" if trail_armed else ""
            action = f"尚餘約 {remain} 個交易日；距參考停利 {(tp_px / curr_px - 1) * 100:+.1f}%、距停損 {(sl_px / curr_px - 1) * 100:+.1f}%{tr_note}"

        if urgent:
            has_urgent = True

        records.append(
            {
                "狀態": status,
                "代號": code,
                "名稱": name,
                "股數": int(round(shares)),
                "買進均價": round(cost_px, 2),
                "最新收盤": round(curr_px, 2),
                "收盤日期": px_date or today_iso,
                "未實現損益(元)": pnl_twd,
                "報酬率(%)": ret_pct,
                "停利點": tp_px,
                "收盤硬停損": sl_px,
                "已持有交易日": held_days,
                "時間停損日": deadline_str,
                "建議動作": action,
                "備註": note,
                "urgent": urgent,
            }
        )

    return records, has_urgent


def track_short_history_performance(history_dir: Path) -> dict:
    """追蹤 history_short/short_picks_YYYY-MM-DD.csv 歷史短線訊號真實勝率（含稅費）"""
    if not history_dir.exists():
        return {
            "ok": True,
            "snapshots": 0,
            "evaluated_trades": 0,
            "win_rate_pct": 0.0,
            "avg_net_return_pct": 0.0,
            "trades": [],
        }

    files = sorted(glob.glob(str(history_dir / "short_picks_*.csv")))
    raw_entries = []
    tickers_needed: set[str] = set()

    for f in files:
        m = re.search(r"short_picks_(\d{4}-\d{2}-\d{2})\.csv$", os.path.basename(f))
        if not m:
            continue
        sig_date = m.group(1)
        try:
            df = pd.read_csv(f, dtype={"代號": str})
        except Exception:
            continue
        if df.empty:
            continue
        for _, r in df.iterrows():
            code = str(r.get("代號", "")).strip()
            shares = float(pd.to_numeric(r.get("建議零股股數", 0), errors="coerce") or 0.0)
            if not code or shares <= 0:
                continue
            mkt = str(r.get("市場", "上市")).strip()
            tk = f"{code}.TWO" if mkt == "上櫃" else f"{code}.TW"
            tickers_needed.add(tk)
            raw_entries.append(
                {
                    "sig_date": sig_date,
                    "code": code,
                    "name": str(r.get("名稱", code)),
                    "ticker": tk,
                    "signal_type": str(r.get("訊號類型", "")),
                    "prev_close": float(pd.to_numeric(r.get("前日收盤", np.nan), errors="coerce")),
                }
            )

    if not raw_entries:
        return {
            "ok": True,
            "snapshots": len(files),
            "evaluated_trades": 0,
            "win_rate_pct": 0.0,
            "avg_net_return_pct": 0.0,
            "trades": [],
        }

    ohlcv_map = picker.fetch_ohlcv_batch(sorted(tickers_needed), period="6mo", max_workers=6)

    # 非重疊事件去重：同一標的在 MAX_HOLD_DAYS 持倉視窗內重複上榜只計為 1 筆獨立追蹤交易，杜絕多頭連漲重複灌水勝率
    all_sig_dates = sorted({e["sig_date"] for e in raw_entries})
    date_to_idx = {d: i for i, d in enumerate(all_sig_dates)}
    indexed_entries = [{**e, "bar_idx": date_to_idx[e["sig_date"]]} for e in raw_entries]
    dedup_entries = purge_overlapping_signals(indexed_entries, cooldown_bars=MAX_HOLD_DAYS, ticker_key="code", bar_idx_key="bar_idx")

    eval_trades = []
    for ent in dedup_entries:
        df_px = ohlcv_map.get(ent["ticker"])
        if df_px is None or df_px.empty:
            continue
        sig_ts = pd.to_datetime(ent["sig_date"])
        # 尋找訊號日當天或之後最近一個交易日作為進場日（嚴格檢查真實開盤價）
        future = df_px[df_px.index >= sig_ts]
        if future.empty:
            continue
        entry_dt = future.index[0]
        entry_open = float(future["Open"].iloc[0])
        if not (np.isfinite(entry_open) and entry_open > 0):
            continue

        # 跳空逾 +3% 依紀律放棄進場
        if np.isfinite(ent["prev_close"]) and ent["prev_close"] > 0:
            if (entry_open / ent["prev_close"] - 1.0) > 0.03:
                continue

        buy_eff = entry_open * (1.0 + SLIPPAGE_ONE_WAY)
        window = future.iloc[: MAX_HOLD_DAYS + 1]
        exit_dt = window.index[-1]
        raw_exit_px = float(window["Close"].iloc[-1])
        reason = f"滿{min(len(future), MAX_HOLD_DAYS)}日隔日開盤結算" if len(future) > MAX_HOLD_DAYS else f"持有中(第{len(future)}日)"
        if len(future) > MAX_HOLD_DAYS:
            nxt_o = float(future["Open"].iloc[MAX_HOLD_DAYS])
            if np.isfinite(nxt_o) and nxt_o > 0:
                exit_dt = future.index[MAX_HOLD_DAYS]
                raw_exit_px = nxt_o

        peak_cl = buy_eff
        for i_day in range(min(len(future), MAX_HOLD_DAYS)):
            cl = float(future["Close"].iloc[i_day])
            if not (np.isfinite(cl) and cl > 0):
                continue
            if cl > peak_cl:
                peak_cl = cl
            cur_ret = cl / buy_eff - 1.0
            peak_ret = peak_cl / buy_eff - 1.0
            drop_from_peak = cl / peak_cl - 1.0

            trig_reason = None
            if cur_ret <= -DEFAULT_SL_PCT:
                trig_reason = f"T+1開盤(-{int(DEFAULT_SL_PCT*100)}%硬停損)"
            elif peak_ret >= TRAIL_ARM_PCT and drop_from_peak <= -TRAIL_DROP_PCT:
                trig_reason = "T+1開盤(移動停利+12%/-6%)"

            if trig_reason:
                # 嚴格 T+1 開盤出場（若次日尚無資料則暫以當日收盤估算）
                if i_day + 1 < len(future):
                    nxt_o = float(future["Open"].iloc[i_day + 1])
                    exit_dt = future.index[i_day + 1]
                    raw_exit_px = nxt_o if (np.isfinite(nxt_o) and nxt_o > 0) else cl
                else:
                    exit_dt = future.index[i_day]
                    raw_exit_px = cl
                reason = trig_reason
                break

        sell_eff = raw_exit_px * (1.0 - SLIPPAGE_ONE_WAY)
        net_ret = ((sell_eff * (1.0 - SELL_FEE - STOCK_TAX)) / (buy_eff * (1.0 + BUY_FEE)) - 1.0) * 100.0
        eval_trades.append(
            {
                "訊號日": ent["sig_date"],
                "進場日": entry_dt.strftime("%Y-%m-%d"),
                "出場/追蹤日": exit_dt.strftime("%Y-%m-%d"),
                "訊號類型": ent["signal_type"],
                "代號": ent["code"],
                "名稱": ent["name"],
                "開盤進場價": round(entry_open, 2),
                "出場/最新價": round(raw_exit_px, 2),
                "淨報酬(%)": round(net_ret, 2),
                "狀態": reason,
            }
        )

    if eval_trades:
        tdf = pd.DataFrame(eval_trades)
        win_rate = float((tdf["淨報酬(%)"] > 0).mean() * 100.0)
        avg_ret = float(tdf["淨報酬(%)"].mean())
        tdf.to_csv(BASE_DIR / "short_term_perf_summary.csv", index=False, encoding="utf-8-sig")
    else:
        win_rate = 0.0
        avg_ret = 0.0

    summary = {
        "ok": True,
        "snapshots": len(files),
        "evaluated_trades": len(eval_trades),
        "win_rate_pct": round(win_rate, 1),
        "avg_net_return_pct": round(avg_ret, 2),
        "trades": eval_trades,
    }
    (BASE_DIR / "short_term_perf_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def render_exit_report_html(records: list[dict], perf: dict, today_str: str, run_ts: str, has_urgent: bool) -> str:
    """輸出盤後短線出場警報／每日盤後持股損益 HTML 信件"""
    banner_bg = "#b91c1c" if has_urgent else "#0f766e"
    banner_title = (
        f"【{today_str}台股短期出場警報】🚨 有持股觸發出場條件！"
        if has_urgent
        else f"【{today_str}台股短期盤後持股損益】🛡️ 無緊急警報｜目前持股狀態"
    )
    tot_pnl = sum(int(r["未實現損益(元)"]) for r in records if isinstance(r.get("未實現損益(元)"), (int, float)))
    tot_pnl_str = f"{tot_pnl:+,} 元" if records else "0 元"
    tot_pnl_badge = f"目前持有 {len(records)} 檔 ｜ 短線合計未實現損益：{tot_pnl_str}"

    if not records:
        rows_html = """
        <tr>
          <td colspan="10" style="padding:20px; text-align:center; color:#64748b;">
            目前 <code>short_term_holdings.csv</code> 尚無持有部位。買進成交後請於該檔新增一行即可自動開啟每日 14:35 出場監控。
          </td>
        </tr>
        """
    else:
        parts = []
        for r in records:
            bg = "#fef2f2" if r["urgent"] else "#ffffff"
            pnl = r["未實現損益(元)"]
            pnl_str = f"{pnl:+,} 元" if isinstance(pnl, (int, float)) else str(pnl)
            ret = r["報酬率(%)"]
            ret_str = f"{ret:+.2f}%" if isinstance(ret, (int, float)) else str(ret)
            ret_col = "#dc2626" if (isinstance(ret, (int, float)) and ret > 0) else "#16a34a"
            parts.append(
                f"""
                <tr style="background:{bg};">
                  <td style="padding:8px 4px; vertical-align:top;">
                    <strong style="font-size:11.5px;white-space:nowrap;">{r['代號']} {r['名稱']}</strong><br>
                    <span style="font-size:10px;font-weight:700;">{r['狀態']}</span>
                  </td>
                  <td style="padding:8px 4px; text-align:right; vertical-align:top; font-size:10.5px;">
                    <strong>{r['股數']:,}股</strong><br>
                    <span style="color:#64748b;">均 {r['買進均價']:.2f}</span>
                  </td>
                  <td style="padding:8px 4px; text-align:right; vertical-align:top; font-size:10.5px;">
                    <strong>{r['最新收盤']}</strong><br>
                    <span style="font-weight:700; color:{ret_col};">{pnl_str} ({ret_str})</span>
                  </td>
                  <td style="padding:8px 4px; text-align:right; vertical-align:top; font-size:10px;">
                    <span style="color:#be123c;font-weight:600;">利 {r['停利點']}</span><br>
                    <span style="color:#16a34a;font-weight:600;">損 {r['收盤硬停損']}</span><br>
                    <span style="color:#64748b;">第{r['已持有交易日']}日｜{r['時間停損日']}</span>
                  </td>
                </tr>
                <tr style="background:{bg}; border-bottom:1px solid #cbd5e1;">
                  <td colspan="4" style="padding:3px 4px 8px 4px; font-size:10.5px; color:#334155;">
                    <strong>建議：</strong>{r['建議動作']}
                  </td>
                </tr>
                """
            )
        rows_html = "\n".join(parts)

    perf_note = (
        f"歷史短線訊號存檔（<code>history_short/</code>）：共 {perf['snapshots']} 期、已追蹤 {perf['evaluated_trades']} 筆實際進場訊號，"
        f"勝率 <strong>{perf['win_rate_pct']:.1f}%</strong>、平均單筆淨報酬 <strong>{perf['avg_net_return_pct']:+.2f}%</strong>。"
        if perf["evaluated_trades"] > 0
        else f"歷史短線訊號存檔（<code>history_short/</code>）：目前累計 {perf['snapshots']} 期，尚待累積有效進場訊號後自動計算實盤勝率。"
    )

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head><meta charset="UTF-8"></head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans TC', sans-serif; background:#f1f5f9; padding:12px; margin:0;">
  <div style="max-width:680px; margin:0 auto; background:#ffffff; border-radius:12px; overflow:hidden; box-shadow:0 4px 12px rgba(15,23,42,0.08);">
    <div style="background:{banner_bg}; color:#ffffff; padding:16px 18px;">
      <h2 style="margin:0 0 4px 0; font-size:18px;">{banner_title}</h2>
      <p style="margin:0; font-size:11.5px; color:#f1f5f9;">{tot_pnl_badge} ｜ 檢查時間：{run_ts}</p>
    </div>
    <div style="padding:14px 14px;">
      <table style="width:100%; border-collapse:collapse; table-layout:fixed; font-size:11px; line-height:1.4;">
        <thead>
          <tr style="background:#e2e8f0; color:#1e293b;">
            <th style="width:28%; padding:7px 4px; text-align:left;">標的／狀態</th>
            <th style="width:20%; padding:7px 4px; text-align:right;">股數／均價</th>
            <th style="width:26%; padding:7px 4px; text-align:right;">收盤／損益</th>
            <th style="width:26%; padding:7px 4px; text-align:right;">利／損／到期</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
      <div style="margin-top:12px; padding:10px 12px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; font-size:11px; color:#334155;">
        📊 {perf_note}
      </div>
    </div>
  </div>
</body>
</html>
"""


def run_exit_monitor() -> dict:
    """執行每日 14:35 盤後持股出場監控與 history_short/ 歷史短線對帳"""
    picker.load_dotenv_file()
    now_tw = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
    today_tw = now_tw.date()
    today_str = today_tw.strftime("%Y-%m-%d")
    run_ts = now_tw.strftime("%Y-%m-%d %H:%M (台北時間)")

    if not twcal.is_tw_trading_day(today_tw):
        print(f"今日（{today_str}）為台灣股市休市日，仍可執行靜態檢視。")

    print("1/2 併發讀取官方收盤價、檢核持股與掃描 history_short/ 歷史短線訊號對帳...")
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_perf = pool.submit(track_short_history_performance, HISTORY_SHORT_DIR)
        official_prices = fetch_latest_official_closes()
        records, has_urgent = monitor_active_holdings(HOLDINGS_FILE, official_prices, today_tw)
        perf = f_perf.result()

    html_doc = render_exit_report_html(records, perf, today_str, run_ts, has_urgent)
    (BASE_DIR / "short_term_exit_report.html").write_text(html_doc, encoding="utf-8")

    summary = {
        "checked_at_tw": run_ts,
        "today": today_str,
        "is_trading_day": twcal.is_tw_trading_day(today_tw),
        "holding_count": len(records),
        "has_urgent_alerts": has_urgent,
        "holdings": records,
        "history_perf": {
            "snapshots": perf["snapshots"],
            "evaluated_trades": perf["evaluated_trades"],
            "win_rate_pct": perf["win_rate_pct"],
            "avg_net_return_pct": perf["avg_net_return_pct"],
        },
    }
    (BASE_DIR / "short_term_exit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"盤後出場監控完成：目前持股 {len(records)} 檔｜緊急出場警報={has_urgent}")
    if records:
        for r in records:
            print(f"  - {r['狀態']} | {r['代號']} {r['名稱']} | 現價 {r['最新收盤']} | {r['建議動作']}")
    print(f"歷史短線追蹤：共 {perf['snapshots']} 期、已評估 {perf['evaluated_trades']} 筆（勝率 {perf['win_rate_pct']:.1f}%）")
    return summary


if __name__ == "__main__":
    run_exit_monitor()
