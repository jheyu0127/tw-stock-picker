"""台股 1～10 日零股短線波段雷達（short_term_scanner.py｜v4.0 去重複／風險調整品質動能＋放寬停損利版）。

依 10 年期（2017–2026）PIT 動態流動性池、嚴格 T+1 開盤進出、0.20% 單邊滑價與 CPCV/Walk-Forward 實證升級：
  - 淘汰 10 年負期望追價訊號（B/C/K，原 PF 0.87～0.94），全面升級為正期望雙核心梯隊：
      1. 🌊 W2｜強勢五日淺回檔（Skip-5 動能 > 10%、相對 0050 強勢 RS60 > 0、近 5 日淺回檔、低乖離）
      2. 🔥 M2｜風險調整品質動能領頭羊（Skip-5 品質動能 × R² ÷ 60 日波動率，優先低雜訊趨勢平滑股）
  - 放寬停損／停利與續榜降摩擦（10 年實證 CAGR 由舊實盤 -10.02% 躍升至 +12.27%，PF 1.40，5 折 WF OOS +12.61%）：
      - 收盤硬停損由 -7% 放寬至 -10%（隔日開盤執行，降低台股短線震盪洗盤）
      - 取消舊版 +8% 硬停利截斷，改採「參考停利 +16%（3.0 ATR）＋ 漲逾 +12% 啟動、高點回撤 6% 移動停利」
      - 持有週期延展至 10 個交易日 ＋ Top-10 續榜免摩擦展期（大幅壓低零股來回 0.985% 交易摩擦）
      - 盤後監控同步啟用 0050 跌破季線（-1.5% 緩衝）防禦出場保護
"""

import datetime
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import ai_stock_agent as agent_mod
import free_tw_all_picker as picker
import kronos_scorer as kronos_mod
import tw_calendar as twcal
from core.config import roc_to_iso

BASE_DIR = Path(__file__).resolve().parent

UNIT_BUDGET = 25000              # 單筆短線零股建議投入：25,000 元（4 檔滿倉 = 10 萬元）
MAX_PICKS = 4                    # 穩定補滿 4 檔正期望標的（W2 -> M2 梯隊遞補，相關係數 <= 0.70 去重）
ROLLOVER_RANK_N = 10             # v4.0：第 10 日到期若仍在合格前 10 名且大盤開放，免摩擦展期續抱
POOL_SIZE = 200                  # 真總市值前 200 大高流動性龍頭
MIN_AVG_VAL_20 = 150_000_000     # 20 日均成交額 >= 1.5 億元（確保零股盤中好成交）
CLOSE_SL_PCT = 0.10              # v4.0 放寬：收盤跌破 -10% 觸發，隔日開盤硬停損
TP_REF_PCT = 0.16                # v4.0 放寬：目標參考停利 +16%（不於 +8% 提前截斷大波段）
TRAIL_ARM_PCT = 0.12             # v4.0 移動停利啟動門檻：收盤帳面獲利達 +12%
TRAIL_DROP_PCT = 0.06            # v4.0 移動停利回撤門檻：自進場後收盤高點回撤 >= 6% 隔日開盤鎖利
HOLD_TRADING_DAYS = 10           # v4.0：滿 10 個交易日時間停損（不在 Top 10 續榜才結清）
MAX_SHORT_CORR = 0.70            # 短線族群分散：60 日日報酬相關係數上限 0.70

# 隔夜盤前與大盤高波動風控門檻
NIGHT_TX_SHOCK_PCT = -1.5        # 台指期夜盤跌幅達 -1.5% 觸發隔夜警戒
US_TECH_SHOCK_PCT = -2.5         # 費半或台積電 ADR 單日跌幅達 -2.5% 觸發隔夜警戒
NIGHT_GAP_WARN_PCT = 1.5         # 台指期夜盤大漲 >= +1.5% 提醒開盤防跳空追高
DEFENSE_VOL10_PCT = 18.0         # 0050 近 10 日年化波動率 >= 18%（未達 25%）觸發兩段式防禦半倉
HIGH_VOL10_GATE_PCT = 25.0       # 0050 近 10 日年化波動率 >= 25% 觸發高波防雷


def _parse_roc_yyyymmdd(raw: str) -> str | None:
    """將民國 7 碼日期轉為西元 'YYYY-MM-DD'（委派 core.config.roc_to_iso）"""
    res = roc_to_iso(raw)
    return res or None


def fetch_upcoming_exdiv_map(start_date: datetime.date, end_date_str: str) -> dict[str, str]:
    """抓取 TWSE（TWT48U_ALL）與 TPEx（tpex_exright_prepost）未來 7 交易日內除權息預告"""
    start_str = start_date.strftime("%Y-%m-%d")
    exdiv_map: dict[str, str] = {}

    # 1. 上市 TWSE 除權息預告表
    try:
        rows_l = picker.fetch_json("https://openapi.twse.com.tw/v1/exchangeReport/TWT48U_ALL", retries=2, delay=2)
        for r in rows_l:
            code = str(r.get("Code", "")).strip()
            ex_dt = _parse_roc_yyyymmdd(r.get("Date", ""))
            if not (code and ex_dt and start_str <= ex_dt <= end_date_str):
                continue
            kind = str(r.get("Exdividend", "除權息")).strip() or "除權息"
            if kind in ("息", "權", "權息"):
                kind = f"除{kind}"
            cash = pd.to_numeric(str(r.get("CashDividend", "")).replace(",", ""), errors="coerce")
            cash_txt = f"({float(cash):.2f}元)" if (pd.notna(cash) and float(cash) > 0) else ""
            exdiv_map[code] = f"📅 {ex_dt} {kind}{cash_txt}"
    except Exception as e:
        print(f"警告：TWSE 除權息預告表讀取失敗 -> {e}")

    # 2. 上櫃 TPEx 除權息預告表
    try:
        rows_o = picker.fetch_json("https://www.tpex.org.tw/openapi/v1/tpex_exright_prepost", retries=2, delay=2)
        for r in rows_o:
            code = str(r.get("SecuritiesCompanyCode", "")).strip()
            ex_dt = _parse_roc_yyyymmdd(r.get("ExRrightsExDividendDate", ""))
            if not (code and ex_dt and start_str <= ex_dt <= end_date_str):
                continue
            kind = str(r.get("ExRrightsExDividend", "除權息")).strip() or "除權息"
            cash = pd.to_numeric(str(r.get("CashDividend", "")).replace(",", ""), errors="coerce")
            cash_txt = f"({float(cash):.2f}元)" if (pd.notna(cash) and float(cash) > 0) else ""
            exdiv_map[code] = f"📅 {ex_dt} {kind}{cash_txt}"
    except Exception as e:
        print(f"警告：TPEx 除權息預告表讀取失敗 -> {e}")

    return exdiv_map


def compute_night_buy_shift(overnight: dict) -> tuple[float, str]:
    """依台指期夜盤漲跌幅動態微調隔日可買進區間基準，貼近 09:00 真實開盤價"""
    tx_n = overnight.get("tx", {}).get("night")
    if not tx_n:
        return 0.0, "無夜盤校正"
    npct = float(tx_n.get("pct", 0.0))
    if npct <= -0.3:
        # 夜盤偏弱：買進區間向下微幅平移（0.5 倍夜盤跌幅，最多下修 -1.2%）
        shift = max(-0.012, (npct / 100.0) * 0.50)
        return shift, f"夜盤校正 {shift * 100:+.2f}%"
    if npct >= 0.5:
        # 夜盤偏強：買進區間小幅上移（0.3 倍夜盤漲幅，最多 +0.8%，仍嚴守不追高）
        shift = min(0.008, (npct / 100.0) * 0.30)
        return shift, f"夜盤校正 {shift * 100:+.2f}%"
    return 0.0, "夜盤持平"


def filter_relevant_news(code: str, name: str, raw_news: list[dict]) -> list[dict]:
    """過濾 Google News RSS 雜訊：只保留標題包含公司簡稱或台股代號的相關新聞"""
    cleaned = []
    for item in raw_news:
        title = item.get("title", "")
        if (name and name in title) or (code and code in title):
            cleaned.append(item)
    return cleaned[:3]


def sync_stock_tail_with_today(
    ohlcv: pd.DataFrame,
    quote_date_str: str,
    close_px: float,
    trade_vol: float,
    open_px: float = np.nan,
    high_px: float = np.nan,
    low_px: float = np.nan,
) -> pd.DataFrame:
    """若證交所／櫃買中心最新真實收盤日比 Yahoo 晚（或同日需校正），以官方完整 OHLCV 補齊尾端"""
    if ohlcv is None or ohlcv.empty or not quote_date_str or quote_date_str == "未知":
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
    except Exception:
        pass
    return ohlcv


def fetch_tx_futures_all() -> dict:
    """抓取台指期全（近月合約一般日盤 ＋ 最新盤後夜盤），優先使用 FinMind，並以期交所 TAIFEX OpenAPI 互補"""
    info = {
        "contract": "—",
        "day": None,     # {"date", "close", "chg", "pct"}
        "night": None,   # {"date", "close", "chg", "pct"}
        "source": "無法取得",
    }

    # 1) FinMind TaiwanFuturesDaily（含 position 日盤與 after_market 夜盤）
    try:
        start_s = (datetime.date.today() - datetime.timedelta(days=10)).strftime("%Y-%m-%d")
        rows = picker.fetch_finmind_dataset("TaiwanFuturesDaily", "TX", start_s)
        valid = [
            r
            for r in rows
            if re.fullmatch(r"\d{6}", str(r.get("contract_date", "")).strip())
            and pd.to_numeric(r.get("close"), errors="coerce") > 0
        ]
        if valid:
            # 依日期找最新一筆，並於該日取最近月份（最小 YYYYMM）
            latest_dt = max(str(r["date"]) for r in valid)
            latest_rows = [r for r in valid if str(r["date"]) == latest_dt]
            near_contract = min(str(r["contract_date"]).strip() for r in latest_rows)
            info["contract"] = near_contract
            info["source"] = "FinMind"

            def _extract_session(sess_name: str):
                # 先找最新日近月，找不到則往前找最近一筆該時段近月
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
    except Exception:
        pass

    # 2) 期交所 TAIFEX OpenAPI 備援補齊（若 FinMind 缺夜盤或日盤）
    if info["day"] is None or info["night"] is None:
        try:
            raw_list = picker.fetch_json("https://openapi.taifex.com.tw/v1/DailyMarketReportFut", retries=2, delay=2)
            tx_rows = [
                x for x in raw_list
                if x.get("Contract") == "TX"
                and re.fullmatch(r"\d{6}", str(x.get("ContractMonth(Week)", "")).strip())
                and pd.to_numeric(x.get("Last"), errors="coerce") > 0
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
                    pct_v = float(pd.to_numeric(pct_raw, errors="coerce")) if pct_raw else (
                        (chg_v / (last_v - chg_v) * 100.0) if (last_v - chg_v) > 0 else 0.0
                    )
                    rec = {"date": dt_fmt, "close": last_v, "chg": chg_v, "pct": round(pct_v, 2)}
                    if x.get("TradingSession") == "一般" and info["day"] is None:
                        info["day"] = rec
                    elif x.get("TradingSession") == "盤後" and info["night"] is None:
                        info["night"] = rec
        except Exception:
            pass

    return info


def fetch_overnight_context() -> dict:
    """整合台指期全（日盤＋夜盤）、費城半導體（^SOX）、台積電 ADR（TSM）與 VIX 隔夜風險判讀"""
    tx_info = fetch_tx_futures_all()
    macro_map = picker.fetch_ohlcv_batch(["^SOX", "TSM", "^VIX"], period="6mo", max_workers=3)

    def _summarize_ticker(tk: str) -> dict | None:
        df = macro_map.get(tk)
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

    sox = _summarize_ticker("^SOX")
    tsm = _summarize_ticker("TSM")
    vix = _summarize_ticker("^VIX")

    shock_reasons = []
    gap_warnings = []

    if tx_info.get("night") is not None:
        npct = tx_info["night"]["pct"]
        if npct <= NIGHT_TX_SHOCK_PCT:
            shock_reasons.append(f"台指期夜盤大跌 {npct:+.2f}%（{tx_info['night']['chg']:+.0f} 點）")
        elif npct >= NIGHT_GAP_WARN_PCT:
            gap_warnings.append(f"台指期夜盤大漲 {npct:+.2f}%（{tx_info['night']['chg']:+.0f} 點），開盤極易向上跳空")

    if sox is not None:
        if sox["ret1_pct"] <= US_TECH_SHOCK_PCT:
            shock_reasons.append(f"費城半導體重挫 {sox['ret1_pct']:+.2f}%")
        elif sox["ret1_pct"] >= 2.5:
            gap_warnings.append(f"費城半導體大漲 {sox['ret1_pct']:+.2f}%")

    if tsm is not None:
        if tsm["ret1_pct"] <= US_TECH_SHOCK_PCT:
            shock_reasons.append(f"台積電 ADR 重挫 {tsm['ret1_pct']:+.2f}%")

    if vix is not None and vix["close"] >= 28.0:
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


def run_short_term_scanner(output_dir: str = ".") -> dict:
    """執行盤前 1～7 天零股短線狙擊掃描（整合 0050 ＋ 台指期全 ＋ 費半／TSM 隔夜風控）"""
    picker.load_dotenv_file()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("1/5 讀取全市場真總市值、5 日投信籌碼與官方注意／處置公告...")
    market_info = picker.load_market_data()
    all_stocks = market_info["all_stocks"]
    latest_twse_date = market_info["latest_twse_date"]

    print("2/5 讀取台指期全（日盤＋夜盤）、費城半導體（^SOX）、台積電 ADR（TSM）與 VIX...")
    overnight = fetch_overnight_context()

    print("3/5 檢查 0050 短線風險閘門（含 FinMind 最新交易日補齊）...")
    df0050 = picker.fetch_ohlcv_retry("0050.TW", period="1y")
    df0050, source_0050 = picker.sync_0050_with_finmind(df0050)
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
        if p0 < ma20_0 or vol10_0_pct >= DEFENSE_VOL10_PCT:
            market_mode = "DEFENSE_HALF"
            watch_only = False
            defense_half_mode = True
            def_reason = "0050 跌破月線" if p0 < ma20_0 else f"10日波動升溫至 {vol10_0_pct:.1f}% ≥ {DEFENSE_VOL10_PCT:.0f}%"
            gate_title = f"🟡 短線防禦半倉模式（{def_reason}｜單筆 {UNIT_BUDGET // 2:,} 元，4 檔共 5 萬元）"
            gate_color = "#d97706"
            gate_note = f"0050 收盤 {p0:.2f} 仍守穩季線 {ma60_0:.2f}（月線 {ma20_0:.2f}｜10日波動 {vol10_0_pct:.1f}%），啟動 v3.1 兩段式防禦半倉（0.5x）並優先啟用低回撤 W 五日淺回檔補位（實證 MDD 壓低至 -20.1%）。"
        else:
            market_mode = "ACTIVE"
            watch_only = False
            gate_title = f"🟢 短線多頭滿倉模式（0050 站穩月季線｜單筆 {UNIT_BUDGET:,} 元，補滿 {MAX_PICKS} 檔）"
            gate_color = "#dc2626"
            gate_note = f"0050 收盤 {p0:.2f} 站穩月線 {ma20_0:.2f} 與季線 {ma60_0:.2f}（10日年化波動 {vol10_0_pct:.1f}%），多頭順風開放 B／C／K／M 四象限滿編訊號。"
    elif p0 >= ma20_0:
        market_mode = "CAUTIOUS_WATCH"
        watch_only = True
        gate_title = f"🟡 短線反彈觀察模式（0050 站回月線但低於季線｜0 元空手觀察，待站上季線再出手）"
        gate_color = "#d97706"
        gate_note = f"0050 收盤 {p0:.2f} 雖站回月線 {ma20_0:.2f}，惟仍在季線 {ma60_0:.2f} 下方（10日波動 {vol10_0_pct:.1f}%）；對齊 10 年去過度擬合紀律，季線下不硬做短多，僅列 Top {MAX_PICKS} 觀察。"
    else:
        market_mode = "WATCH_ONLY"
        watch_only = True
        gate_title = f"🔴 短線空頭避險模式（0050 低於月線與季線｜0 元空手，僅列 Top {MAX_PICKS} 觀察訊號）"
        gate_color = "#16a34a"
        gate_note = f"0050 收盤 {p0:.2f} 同時低於月線 {ma20_0:.2f} 與季線 {ma60_0:.2f}（10日波動 {vol10_0_pct:.1f}%）；空頭逆風期嚴守 0 元觀望。"

    # 高波動防雷硬風控覆寫（方案 3A：4 年連續 4/4 年驗證 Vol10 >= 25% 期間短線平均報酬為負期望 -0.37%、PF 0.89）
    high_vol_guard = vol10_0_pct >= HIGH_VOL10_GATE_PCT
    if high_vol_guard and not watch_only:
        market_mode = "HIGH_VOL_GUARD"
        watch_only = True
        gate_title = f"🌊 0050 高波動防雷警戒（10日年化波動 {vol10_0_pct:.1f}% ≥ {HIGH_VOL10_GATE_PCT:.0f}% → 今日暫緩進場，轉 0 股觀察）"
        gate_color = "#b91c1c"
        gate_note = (
            f"0050 近 10 日年化波動率攀升至 {vol10_0_pct:.1f}%（超過 {HIGH_VOL10_GATE_PCT:.0f}% 警戒線）；"
            "4 年台股無前視回測證實此高波區間短線勝率大降且為負期望（-0.37%），今日嚴守 0 股觀望。"
        )
    elif high_vol_guard and watch_only:
        gate_note += f" 🌊 另偵測到 0050 近 10 日年化波動率達 {vol10_0_pct:.1f}%（≥ {HIGH_VOL10_GATE_PCT:.0f}% 高波地雷區），盤勢劇烈震盪，更須嚴守空手。"

    # 隔夜重挫硬風控覆寫：若夜盤或費半／TSM 重挫，即使 0050 原本在多頭也強制降為 0 股觀察防接刀！
    if overnight["overnight_shock"] and not watch_only:
        market_mode = "OVERNIGHT_SHOCK"
        watch_only = True
        gate_title = "🚨 隔夜重挫降溫警戒（費半／TSM／台指夜盤急殺 → 今日暫緩進場，轉 0 股觀察）"
        gate_color = "#b91c1c"
        gate_note = f"觸發原因：{'；'.join(overnight['shock_reasons'])}。開盤易大幅跳空向下，避免盲目接刀，今日改列觀察追蹤。"
    elif overnight["overnight_shock"] and watch_only:
        gate_note += f" 另偵測到隔夜重挫（{'；'.join(overnight['shock_reasons'])}），開盤波動加劇，更須嚴守空手。"
    elif overnight["gap_warnings"]:
        gate_note += f" ⚡ 提醒：{'；'.join(overnight['gap_warnings'])}，請嚴守「跳空逾 +3% 放棄不追」紀律！"

    active_budget = 0 if watch_only else (UNIT_BUDGET // 2 if defense_half_mode else UNIT_BUDGET)
    active_max_n = MAX_PICKS

    pool = all_stocks[
        (~all_stocks["IsPunish"])
        & (all_stocks["Close"] >= 20) & (all_stocks["Close"] <= 1500)
        & (all_stocks["TradeValue"] >= 80_000_000)
    ].copy()
    if pool["MarketCapBillion"].notna().sum() >= POOL_SIZE:
        pool = pool.sort_values("MarketCapBillion", ascending=False).head(POOL_SIZE)
    else:
        pool = pool.sort_values("TradeValue", ascending=False).head(POOL_SIZE)

    print(f"4/5 正在高速掃描真市值前 {len(pool)} 大龍頭股之 v4.0 風險調整 Skip-5 品質動能訊號（W2 強勢五日淺回檔／M2 風險調整品質動能）...")
    ticker_map = {r["Code"]: f"{r['Code']}{r['Suffix']}" for _, r in pool.iterrows()}
    ohlcv_map = picker.fetch_ohlcv_batch(list(ticker_map.values()), period="1y", max_workers=8)

    night_shift, night_shift_label = compute_night_buy_shift(overnight)
    returns_map: dict[str, pd.Series] = {}
    cand_ohlcv_map: dict[str, pd.DataFrame] = {}
    signals = []
    skipped_foreign_dump = 0

    for _, r in pool.iterrows():
        code = r["Code"]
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
        if len(df) < 65:
            continue

        c = df["Close"]
        o = df["Open"].fillna(c)
        h = df["High"].fillna(c)
        l = df["Low"].fillna(c)
        v = df["Volume"].fillna(0.0)

        px = float(c.iloc[-1])
        op = float(o.iloc[-1])
        prev_c = float(c.iloc[-2])
        if prev_c <= 0:
            continue
        ret1 = px / prev_c - 1.0
        if ret1 > 0.085 or ret1 < -0.085:
            continue
        # 無前視排除近 20 交易日內處於興櫃轉上市櫃首五日無漲跌幅限制（單日振幅 > 11.5%）之異常期
        if float(c.pct_change().tail(20).abs().max()) > 0.115:
            continue

        ma5 = float(c.tail(5).mean())
        ma10_prev = float(c.iloc[-11:-1].mean())
        ma20 = float(c.tail(20).mean())
        ma60 = float(c.tail(60).mean())
        avg_val_20 = float((c * v).tail(20).mean())
        if avg_val_20 < MIN_AVG_VAL_20:
            continue

        avg_vol_20 = float(v.tail(20).mean())
        vol_ratio = (float(v.iloc[-1]) / avg_vol_20) if avg_vol_20 > 0 else 0.0
        high20_prev = float(h.iloc[-21:-1].max())
        ret5 = px / float(c.iloc[-6]) - 1.0 if len(c) >= 6 else 0.0
        mom20 = px / float(c.iloc[-21]) - 1.0
        mom60 = px / float(c.iloc[-61]) - 1.0
        mom120 = (px / float(c.iloc[-121]) - 1.0) if len(c) >= 121 else mom60
        # v4.0：Skip-5 動能（避開近 5 日短線過度反轉噪音）、相對 0050 強弱 RS60 與 60 日波動率風險調整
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
        atr14 = picker.compute_atr14(df)
        if atr14 <= 0:
            atr14 = px * 0.03

        # 計算 60 日對數價格趨勢平滑度 R² 與 v4.0 風險調整 Skip-5 品質動能核心
        log_c60 = np.log(c.tail(60).where(c.tail(60) > 0).to_numpy(dtype=float))
        if len(log_c60) == 60 and np.all(np.isfinite(log_c60)) and log_c60[-1] > log_c60[0]:
            cc60 = float(np.corrcoef(np.arange(60, dtype=float), log_c60)[0, 1])
            r2_60 = (cc60 * cc60) if np.isfinite(cc60) else 0.0
        else:
            r2_60 = 0.0
        qual_mom_s5 = (0.60 * mom60_skip5 + 0.40 * mom120_skip5) * (0.75 + 0.25 * r2_60)
        risk_adj_mom = qual_mom_s5 / vol_safe

        rev_sust = float(r["RevSustained"]) if pd.notna(r.get("RevSustained")) else (
            float(r["RevYoY"]) if pd.notna(r.get("RevYoY")) else np.nan
        )
        rev_yoy_disp = float(r["RevYoY"]) if pd.notna(r.get("RevYoY")) else rev_sust
        rev_ok = (not np.isfinite(rev_sust)) or (rev_sust > 0.0)
        rev_clipped = float(np.clip(rev_sust if np.isfinite(rev_sust) else 0.0, -20.0, 150.0))

        trust_1d = float(r["TrustNet"]) / 1000.0
        trust_5d = float(r["TrustNet5D"]) / 1000.0
        foreign_5d = float(r.get("ForeignNet5D", 0.0)) / 1000.0
        trust_days = int(r["TrustBuyDays5D"])
        vol_5d_lots = float(v.tail(5).sum()) / 1000.0
        foreign_ratio_5d = (foreign_5d / (vol_5d_lots + 1.0)) * 100.0 if vol_5d_lots > 0 else 0.0
        inst_ratio_5d = ((trust_5d + foreign_5d) / (vol_5d_lots + 1.0)) * 100.0 if vol_5d_lots > 0 else 0.0

        # 對齊回測之相對籌碼防雷：外資 5 日賣超佔 5 日量 > 5% 且法人合計偏空（< -1%），避免以絕對張數誤殺大型權值股
        if foreign_ratio_5d < -5.0 and inst_ratio_5d < -1.0:
            skipped_foreign_dump += 1
            continue

        matched_type = None
        matched_code = ""
        matched_reason = ""
        score = 0.0
        foreign_bonus = 1.5 if foreign_5d > 0 else 0.0

        # v4.0 10 年實證正期望梯隊（W2 強勢五日淺回檔 ➔ M2 風險調整品質動能領頭羊 ➔ R 季線備援）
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
            matched_reason = f"相對0050強勢(RS60 {rs60*100:+.1f}%)且近5日淺回檔 {ret5*100:+.1f}%，Skip5動能 {mom60_skip5*100:+.1f}%（R² {r2_60:.2f}、波動 {vol60_ann*100:.0f}%{rev_txt}）"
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
            matched_reason = f"站穩月季線且相對0050強勢(RS60 {rs60*100:+.1f}%)，Skip5動能 {mom60_skip5*100:+.1f}%（趨勢R² {r2_60:.2f}、波動 {vol60_ann*100:.0f}%{rev_txt}）"
            score = 100.0 + risk_adj_mom * 40.0 + rev_clipped * 0.12 + foreign_bonus
        elif px > ma60 and rev_ok:
            # 極端系統性崩盤觀察日之防禦備援，確保 4 檔觀察表滿編不留白
            matched_code = "R"
            matched_type = "🛡️ R｜季線抗跌觀察"
            rev_txt = f"，營收YoY {rev_yoy_disp:+.1f}%" if np.isfinite(rev_yoy_disp) else ""
            matched_reason = f"大盤逆風下仍守穩季線（{ma60:.1f}），風險調整品質動能領先{rev_txt}"
            score = 10.0 + risk_adj_mom * 35.0 + rev_clipped * 0.12 + foreign_bonus

        if matched_type:
            returns_map[code] = c.pct_change().dropna().tail(60)
            cand_ohlcv_map[code] = df.copy()

            # 結合台指期夜盤動態校正買進區間中心，並維持極窄掛單帶（總寬度 ~1.5%～2.0%）
            anchor_px = px * (1.0 + night_shift)
            entry_low = picker.round_tw_tick(max(anchor_px * 0.990, anchor_px - 0.30 * atr14))
            entry_high = picker.round_tw_tick(min(anchor_px * 1.010, anchor_px + 0.30 * atr14, px * 1.018))
            if entry_low >= entry_high:
                entry_low = picker.round_tw_tick(anchor_px * 0.992)
                entry_high = picker.round_tw_tick(anchor_px * 1.008)
            chase_abort = picker.round_tw_tick(px * 1.030)
            sl_px = picker.round_tw_tick(anchor_px * (1.0 - CLOSE_SL_PCT))
            tp_target = picker.round_tw_tick(max(anchor_px * (1.0 + TP_REF_PCT), anchor_px + 3.0 * atr14))
            tp_pct = round((tp_target / anchor_px - 1.0) * 100.0, 1)

            shares = int(active_budget // anchor_px) if active_budget > 0 else 0
            est_amt = int(round(shares * anchor_px))
            max_risk_twd = int(round(est_amt * (CLOSE_SL_PCT + 0.00985))) if est_amt > 0 else 0

            signals.append(
                {
                    "訊號類型": matched_type,
                    "代號": code,
                    "市場": r["Market"],
                    "名稱": r["Name"],
                    "總市值(億)": round(float(r["MarketCapBillion"]), 1) if pd.notna(r.get("MarketCapBillion")) else "—",
                    "前日收盤": round(px, 2),
                    "當日漲跌(%)": round(ret1 * 100.0, 2),
                    "可買進區間": f"{picker.format_tw_price(entry_low)}～{picker.format_tw_price(entry_high)}",
                    "買價基準": night_shift_label,
                    "跳空放棄價": picker.format_tw_price(chase_abort),
                    "停利點": picker.format_tw_price(tp_target),
                    "停利幅度(%)": tp_pct,
                    "收盤硬停損(-10%)": picker.format_tw_price(sl_px),
                    "投信5日(張)": int(round(trust_5d)),
                    "外資5日(張)": int(round(foreign_5d)),
                    "法人5日佔比(%)": round(inst_ratio_5d, 1),
                    "投信連買天數": trust_days,
                    "注意股": "⚠️注意股" if bool(r.get("IsNotice", False)) else "正常",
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
            )

    signals.sort(key=lambda x: x["_score"], reverse=True)
    final_picks = []
    skipped_corr = 0
    skipped_daytrade = 0
    skipped_lendfee = 0
    tdcc_date = ""
    kronos_status = "未啟用"
    today_tw = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)).date()
    # 對齊 short_term_exit_monitor.py：買進當日計為第 1 交易日，滿 HOLD_TRADING_DAYS 個交易日即為 + (N - 1) 日
    deadline_str = twcal.add_tw_trading_days(today_tw, HOLD_TRADING_DAYS - 1)
    rollover_top10_codes: list[str] = []

    if signals:
        print(f"5/5 初篩出 {len(signals)} 檔候選訊號（已排除土洋對作 {skipped_foreign_dump} 檔），正在對前 28 檔執行 Kronos-mini 7 日 AI 推論、當沖/借券雙防雷、TDCC 大戶表、融資檢核與新聞比對以穩定補滿 {MAX_PICKS} 檔...")
        # 對初篩前 28 檔執行輕量 Kronos-mini 7 日推論、FinMind 融資/當沖/借券體檢與 TDCC 免費大戶表（確保雙防雷與相關係數去重後穩定補滿 4 檔）
        top_for_eval = signals[:28]
        top_codes = [s["代號"] for s in top_for_eval]
        kronos_input = {s["代號"]: cand_ohlcv_map[s["代號"]] for s in top_for_eval if s["代號"] in cand_ohlcv_map}
        kronos_map, kronos_status = kronos_mod.score_short_term_candidates(kronos_input, lookback=120, pred_len=HOLD_TRADING_DAYS, sample_count=5)
        st_chips_map = picker.audit_short_term_chips_finmind(top_codes, cand_ohlcv_map)
        tdcc_map, tdcc_date = picker.fetch_tdcc_major_holders()
        exdiv_map = fetch_upcoming_exdiv_map(today_tw, deadline_str)

        for s in top_for_eval:
            km = kronos_map.get(s["代號"])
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

            # 依 Kronos AI 共振強度與注意股防雷動態分級零股預算（注意股強制上限 0.5x 並略降排序優先度）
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
            s["最大風險(元)"] = int(round(amt_adj * (CLOSE_SL_PCT + 0.00985))) if amt_adj > 0 else 0
            s["倉位層級"] = f"觀察 ({tlabel})" if watch_only else tlabel

            # 未來 7 個交易日內除權息預告與高殖利率（>= 3%）貼息防雷降序
            ex_txt = exdiv_map.get(s["代號"], "無")
            if ex_txt != "無":
                m_cash = re.search(r"\(([0-9.]+)元\)", ex_txt)
                if m_cash and anc_px > 0:
                    div_yld = float(m_cash.group(1)) / anc_px * 100.0
                    if div_yld >= 3.0:
                        s["_score"] -= 5.0
                        ex_txt = f"{ex_txt} ⚠️殖利率{div_yld:.1f}%"
            s["7日除權息預告"] = ex_txt

            # FinMind 短線實證體檢（10 日融資變化、前日當沖比 >= 45% 與近 5 日平均借券費率 >= 3.0%）
            sc = st_chips_map.get(s["代號"], {})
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

            # TDCC 免費官方集保 400 張／1,000 張大戶持股比例
            td = tdcc_map.get(s["代號"], {})
            s["400張大戶(%)"] = td.get("big400_pct", "—")
            s["1000張大戶(%)"] = td.get("big1000_pct", "—")

        top_for_eval.sort(key=lambda x: x["_score"], reverse=True)

        # 記錄通過防雷閘門之前 10 名清單，供盤後監控（short_term_exit_monitor.py）執行 Top-10 續榜免摩擦展期
        for s in top_for_eval:
            dt_pct = s.get("_dt_pct", np.nan)
            lf_pct = s.get("_lend_fee", np.nan)
            if (pd.notna(dt_pct) and float(dt_pct) >= 45.0) or (pd.notna(lf_pct) and float(lf_pct) >= 3.0):
                continue
            if len(rollover_top10_codes) < ROLLOVER_RANK_N:
                rollover_top10_codes.append(s["代號"])

        for s in top_for_eval:
            if len(final_picks) >= active_max_n:
                break
            # 雙防雷硬閘門（當沖 >= 45% 與 借券費率 >= 3.0%）
            dt_pct = s.get("_dt_pct", np.nan)
            if pd.notna(dt_pct) and float(dt_pct) >= 45.0:
                skipped_daytrade += 1
                continue
            lf_pct = s.get("_lend_fee", np.nan)
            if pd.notna(lf_pct) and float(lf_pct) >= 3.0:
                skipped_lendfee += 1
                continue

            # 相關係數去重（<= 0.70），避免 4 檔擠在同一族群齊漲齊跌
            cand_ret = returns_map.get(s["代號"])
            too_corr = False
            if cand_ret is not None:
                for chosen in final_picks:
                    sel_ret = returns_map.get(chosen["代號"])
                    if sel_ret is not None:
                        aligned = pd.concat([cand_ret, sel_ret], axis=1).dropna()
                        if len(aligned) >= 20:
                            cv = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                            if np.isfinite(cv) and cv > MAX_SHORT_CORR:
                                too_corr = True
                                break
            if too_corr:
                skipped_corr += 1
                continue

            mg_chg = s.get("_mg_chg", np.nan)
            s["10日融資(%)"] = round(float(mg_chg), 1) if pd.notna(mg_chg) else "—"
            s["時間停損日"] = deadline_str
            raw_news = agent_mod.fetch_google_news_rss(s["代號"], s["名稱"], limit=6, days=7)
            rel_news = filter_relevant_news(s["代號"], s["名稱"], raw_news)
            s["近7日新聞"] = "；".join([f"({n['date']}) {n['title']}" for n in rel_news]) if rel_news else "近 7 日無顯著焦點新聞"
            final_picks.append(s)

        # 資金總額上限正規化：防止 Kronos 1.25x 加權使 4 檔合計超出可用總資金（active_budget * MAX_PICKS）
        max_total_cap = active_budget * MAX_PICKS
        if max_total_cap > 0 and final_picks:
            sum_mult = sum(float(item.get("_bmult", 1.0)) for item in final_picks)
            if sum_mult > MAX_PICKS:
                scale_down = MAX_PICKS / sum_mult
                for item in final_picks:
                    anc_px = float(item["_anchor_px"])
                    adj_bud = int(round(active_budget * float(item.get("_bmult", 1.0)) * scale_down))
                    sh_n = int(adj_bud // anc_px) if anc_px > 0 else 0
                    amt_n = int(round(sh_n * anc_px))
                    item["建議零股股數"] = sh_n
                    item["預估投入(元)"] = amt_n
                    item["最大風險(元)"] = int(round(amt_n * (CLOSE_SL_PCT + 0.00985))) if amt_n > 0 else 0

        for s in final_picks:
            for priv_k in ("_score", "_anchor_px", "_bmult", "_mg_chg", "_dt_pct", "_lend_fee"):
                s.pop(priv_k, None)

    csv_records = [{k: v for k, v in item.items() if not k.startswith("_")} for item in final_picks]
    picks_df = pd.DataFrame(csv_records)

    # 格式化隔夜 4 張風控卡
    tx_n = overnight["tx"].get("night")
    tx_d = overnight["tx"].get("day")
    tx_contract = overnight["tx"].get("contract", "—")
    if tx_n:
        tx_color = "#16a34a" if tx_n["pct"] <= -1.0 else ("#dc2626" if tx_n["pct"] >= 1.0 else "#d97706")
        tx_title = f"夜盤 {tx_n['close']:,.0f} ({tx_n['chg']:+.0f} / {tx_n['pct']:+.2f}%)"
        day_part = f"日盤 {tx_d['close']:,.0f} ({tx_d['chg']:+.0f} / {tx_d['pct']:+.2f}%)" if tx_d else ""
        tx_detail = f"近月 {tx_contract}｜{tx_n['date']}｜{day_part}"
    elif tx_d:
        tx_color = "#16a34a" if tx_d["pct"] <= -1.0 else ("#dc2626" if tx_d["pct"] >= 1.0 else "#d97706")
        tx_title = f"日盤 {tx_d['close']:,.0f} ({tx_d['chg']:+.0f} / {tx_d['pct']:+.2f}%)"
        tx_detail = f"近月 {tx_contract}｜{tx_d['date']}（夜盤尚待更新）"
    else:
        tx_color, tx_title, tx_detail = "#64748b", "無法取得", "—"

    sox = overnight["sox"]
    if sox:
        sox_color = "#16a34a" if sox["ret1_pct"] <= -1.5 else ("#dc2626" if sox["ret1_pct"] >= 1.0 else "#d97706")
        sox_title = f"{sox['close']:,.0f} ({sox['ret1_pct']:+.2f}%)"
        sox_detail = f"{sox['date']}｜季線乖離 {sox['bias60_pct']:+.1f}%" if sox["bias60_pct"] is not None else sox["date"]
    else:
        sox_color, sox_title, sox_detail = "#64748b", "無法取得", "—"

    tsm = overnight["tsm"]
    if tsm:
        tsm_color = "#16a34a" if tsm["ret1_pct"] <= -1.5 else ("#dc2626" if tsm["ret1_pct"] >= 1.0 else "#d97706")
        tsm_title = f"{tsm['close']:.2f} ({tsm['ret1_pct']:+.2f}%)"
        tsm_detail = f"{tsm['date']}｜季線乖離 {tsm['bias60_pct']:+.1f}%" if tsm["bias60_pct"] is not None else tsm["date"]
    else:
        tsm_color, tsm_title, tsm_detail = "#64748b", "無法取得", "—"

    vix = overnight["vix"]
    if vix:
        vix_color = "#dc2626" if vix["close"] >= 28 else ("#d97706" if vix["close"] >= 20 else "#0f766e")
        vix_title = f"VIX {vix['close']:.1f} ({vix['ret1_pct']:+.1f}%)"
        vix_detail = f"{vix['date']}｜{'高度恐慌' if vix['close'] >= 28 else ('波動升溫' if vix['close'] >= 20 else '情緒平穩')}"
    else:
        vix_color, vix_title, vix_detail = "#64748b", "無法取得", "—"

    print(f"\n=== 【{latest_0050_date}台股短期】 ===")
    print(f"大盤閘門：{gate_title}")
    print(f"隔夜關鍵：台指期全 {tx_title} ｜ 費半 {sox_title} ｜ TSM ADR {tsm_title} ｜ {vix_title}")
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

    # v3.1 自動每日歸檔快照至 history_short/short_picks_YYYY-MM-DD.csv，供盤後監控累積實盤勝率對帳
    # 僅在該交易日快照尚不存在時寫入，避免覆寫已追蹤的歷史檔案導致 CI git pull --rebase 失敗
    if not picks_df.empty and latest_0050_date:
        hist_dir = out_path / "history_short"
        hist_dir.mkdir(parents=True, exist_ok=True)
        hist_file = hist_dir / f"short_picks_{latest_0050_date}.csv"
        if not hist_file.exists():
            picks_df.to_csv(hist_file, index=False, encoding="utf-8-sig")

    now_tw = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
    today_date_str = now_tw.strftime("%Y-%m-%d")
    run_ts = now_tw.strftime("%Y-%m-%d %H:%M (台北時間)")

    if picks_df.empty:
        table_body = """
        <tr>
          <td colspan="4" style="padding: 22px; text-align: center; color: #64748b; font-size: 13px;">
            今日全市場真市值前 200 大龍頭股無符合短線條件之標的，維持空手觀望。
          </td>
        </tr>
        """
    else:
        rows_html = []
        for idx, raw_item in enumerate(final_picks):
            r = raw_item
            bg = "#fffbeb" if watch_only else ("#ffffff" if idx % 2 == 0 else "#f8fafc")
            notice_tag = f'<br><span style="color:#b91c1c;font-size:10px;font-weight:700;">{r["注意股"]}</span>' if r["注意股"] != "正常" else ""
            exdiv_tag = f'<br><span style="color:#7c3aed;font-size:10px;font-weight:700;">{r["7日除權息預告"]}</span>' if r.get("7日除權息預告", "無") != "無" else ""
            margin_tag = f'<br><span style="color:#dc2626;font-size:10px;font-weight:700;">🔥融資過熱({r["10日融資(%)"]}%)</span>' if r.get("融資警示") == "🔥融資過熱" else f'<br><span style="font-size:10px;color:#64748b;">外資{int(r["外資5日(張)"]):+,}｜融資{r["10日融資(%)"]}%</span>'
            if r.get("融資警示") == "🔥融資過熱":
                chip_sub = f'<br><span style="font-size:10px;color:#64748b;">外資{int(r["外資5日(張)"]):+,}</span>{margin_tag}'
            else:
                chip_sub = margin_tag
            dt_v = r.get("前日當沖比(%)", "—")
            lf_v = r.get("5日借券費率(%)", "—")
            b400_v = r.get("400張大戶(%)", "—")
            dt_part = f"當沖{dt_v:.0f}%" if isinstance(dt_v, (int, float)) else ""
            lf_part = f"借券{lf_v:.1f}%" if isinstance(lf_v, (int, float)) else ""
            b400_part = f"大戶{b400_v:.0f}%" if isinstance(b400_v, (int, float)) else ""
            extra_chips = "｜".join([p for p in [dt_part, lf_part, b400_part] if p])
            if extra_chips:
                chip_sub += f'<br><span style="font-size:10px;color:#0f766e;">{extra_chips}</span>'
            tier_txt = r.get("倉位層級", "標準 1.0x")
            shares_txt = f"0 (觀察)<br><span style='font-size:10px;color:#64748b;'>{tier_txt}</span>" if watch_only else f"{int(r['建議零股股數']):,} 股<br><span style='font-size:10px;color:#64748b;'>約 {int(r['預估投入(元)']):,} 元｜{tier_txt}</span>"
            k_val = r.get("Kronos 7日預測(%)", "—")
            k_badge = r.get("Kronos AI判讀", "—")
            k_col = r.get("_kronos_color", "#64748b")
            k_txt = f"<span style='color:{k_col};font-weight:700;'>{k_val:+.2f}%</span><br><span style='font-size:10px;color:{k_col};'>{k_badge}</span>" if isinstance(k_val, (int, float)) else "<span style='color:#64748b;'>—</span>"
            rows_html.append(
                f"""
                <tr style="background-color:{bg};">
                  <td style="padding:8px 4px; vertical-align:top;">
                    <strong style="font-size:11.5px;color:#0f172a;white-space:nowrap;">{r['代號']} {r['名稱']}</strong>
                    <span style="font-size:9.5px;color:#64748b;white-space:nowrap;">({r['市場']})</span><br>
                    <span style="font-size:9.5px;font-weight:700;color:#0f766e;">{r['訊號類型']}</span>{notice_tag}{exdiv_tag}
                  </td>
                  <td style="padding:8px 4px; text-align:right; vertical-align:top; font-size:10.5px;">
                    <strong style="font-size:11.5px;">{r['前日收盤']:.2f}</strong> <span style="font-size:9.5px;color:#dc2626;">{r['當日漲跌(%)']:+.2f}%</span><br>
                    <span style="font-weight:700;color:#b45309;">買 {r['可買進區間']}</span><br>
                    <span style="font-size:9.5px;color:#64748b;">&gt;{r['跳空放棄價']}不追</span>
                  </td>
                  <td style="padding:8px 4px; text-align:right; vertical-align:top; font-size:10.5px;">
                    <span style="font-weight:700;color:#be123c;">利 {r['停利點']}</span><br>
                    <span style="font-weight:700;color:#16a34a;">損 {r['收盤硬停損(-10%)']}</span><br>
                    <span style="font-size:9.5px;color:#64748b;">{r['時間停損日']}</span>
                  </td>
                  <td style="padding:8px 4px; text-align:right; vertical-align:top; font-size:10px; color:#334155;">
                    {k_txt}<br>投信{int(r['投信5日(張)']):+,}<br><strong>{shares_txt}</strong>
                  </td>
                </tr>
                <tr style="background-color:{bg}; border-bottom:1px solid #cbd5e1;">
                  <td colspan="4" style="padding:3px 4px 8px 4px; font-size:10px; color:#475569; line-height:1.5;">
                    <strong>觸發：</strong>{r['觸發原因']}<br>
                    <strong>新聞：</strong>{(str(r['近7日新聞'])[:85] + '…') if len(str(r['近7日新聞'])) > 85 else r['近7日新聞']}
                  </td>
                </tr>
                """
            )
        table_body = "\n".join(rows_html)

    # 內嵌精簡版個人持股總覽（若存在 etf_tracker_summary.json / short_term_exit_summary.json 則自動動態更新）
    holdings_section_html = ""
    try:
        etf_sum_p = out_path / "etf_tracker_summary.json"
        st_exit_p = out_path / "short_term_exit_summary.json"
        etf_rows_h = ""
        st_rows_h = ""
        etf_pnl_sum = 0
        st_pnl_sum = 0
        hold_cnt = 0
        if etf_sum_p.exists():
            etf_data = json.loads(etf_sum_p.read_text(encoding="utf-8")).get("etfs", [])
            for e in etf_data:
                sh = int(e.get("持有股數") or 0)
                if sh <= 0:
                    continue
                hold_cnt += 1
                pnl_v = e.get("含稅費淨損益")
                ret_v = e.get("報酬率(%)")
                if isinstance(pnl_v, (int, float)):
                    etf_pnl_sum += int(pnl_v)
                p_col = "#dc2626" if (isinstance(pnl_v, (int, float)) and pnl_v > 0) else "#16a34a"
                p_str = f"{pnl_v:+,} ({ret_v:+.1f}%)" if isinstance(pnl_v, (int, float)) else "—"
                ex_s = e.get("30日除息預告", "無")
                etf_rows_h += f"""
                <tr style="border-bottom:1px solid #e2e8f0; background:#ffffff;">
                  <td style="padding:6px 5px;"><strong>{e['代號']} {e['名稱']}</strong><br><span style="font-size:10px;color:#64748b;">長線ETF｜{sh:,}股 (均{e.get('買進均價','—')})</span></td>
                  <td style="padding:6px 5px; text-align:right;"><strong>{e.get('最新收盤','—')}</strong><br><span style="font-size:10px;font-weight:700;color:{p_col};">{p_str}</span></td>
                  <td style="padding:6px 5px; text-align:right; font-size:10px; color:#475569;">季線乖離 {e.get('季線乖離(%)','—')}%<br>{ex_s}</td>
                </tr>"""
        if st_exit_p.exists():
            st_data = json.loads(st_exit_p.read_text(encoding="utf-8")).get("holdings", [])
            for h in st_data:
                hold_cnt += 1
                pnl_v = h.get("未實現損益(元)")
                ret_v = h.get("報酬率(%)")
                if isinstance(pnl_v, (int, float)):
                    st_pnl_sum += int(pnl_v)
                p_col = "#dc2626" if (isinstance(pnl_v, (int, float)) and pnl_v > 0) else "#16a34a"
                p_str = f"{pnl_v:+,} ({ret_v:+.1f}%)" if isinstance(pnl_v, (int, float)) else "—"
                row_bg = "#fef2f2" if "破收盤" in h.get("狀態", "") else ("#fffbeb" if "保本" in h.get("狀態", "") else "#ffffff")
                st_rows_h += f"""
                <tr style="border-bottom:1px solid #e2e8f0; background:{row_bg};">
                  <td style="padding:6px 5px;"><strong>{h['代號']} {h['名稱']}</strong><br><span style="font-size:10px;color:#64748b;">{h.get('狀態','')}｜{h.get('股數',0):,}股 (均{h.get('買進均價','—')})</span></td>
                  <td style="padding:6px 5px; text-align:right;"><strong>{h.get('最新收盤','—')}</strong><br><span style="font-size:10px;font-weight:700;color:{p_col};">{p_str}</span></td>
                  <td style="padding:6px 5px; text-align:right; font-size:10px; color:#475569;">利{h.get('停利點','—')}／損{h.get('收盤硬停損','—')}<br>到期 {h.get('時間停損日','—')}</td>
                </tr>"""
        if etf_rows_h or st_rows_h:
            tot_pnl = etf_pnl_sum + st_pnl_sum
            tot_c = "#dc2626" if tot_pnl > 0 else ("#16a34a" if tot_pnl < 0 else "#334155")
            holdings_section_html = f"""
    <div style="padding:14px 20px; background:#f8fafc; border-top:1px solid #e2e8f0;">
      <div style="font-size:13px; font-weight:700; color:#0f172a; margin-bottom:6px; line-height:1.5;">
        💼 我的目前持股總覽（共 {hold_cnt} 檔｜長線 {etf_pnl_sum:+,} 元 ＋ 短線 {st_pnl_sum:+,} 元 ＝ 合計淨損益 <span style="color:{tot_c};">{tot_pnl:+,} 元</span>）
      </div>
      <table style="width:100%; border-collapse:collapse; font-size:11.5px; background:#ffffff;">
        <thead>
          <tr style="background:#e2e8f0; color:#1e293b;">
            <th style="padding:6px 5px; text-align:left;">標的／狀態</th>
            <th style="padding:6px 5px; text-align:right;">收盤／損益</th>
            <th style="padding:6px 5px; text-align:right;">重點／停利損</th>
          </tr>
        </thead>
        <tbody>{etf_rows_h}{st_rows_h}</tbody>
      </table>
    </div>"""
    except Exception:
        holdings_section_html = ""

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head><meta charset="UTF-8"></head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans TC', sans-serif; background:#f1f5f9; padding:12px; margin:0;">
  <div style="max-width:680px; margin:0 auto; background:#ffffff; border-radius:12px; overflow:hidden; box-shadow:0 4px 12px rgba(15,23,42,0.08);">
    <div style="background:linear-gradient(135deg,#1e293b 0%,#0f766e 100%); color:#ffffff; padding:20px 22px;">
      <h2 style="margin:0 0 6px 0; font-size:19.5px;">⚡ 【{today_date_str}台股短期】v4.0 零股波段雷達（1～10 日）＆ 持股總覽</h2>
      <p style="margin:0; font-size:12px; color:#cbd5e1; line-height:1.5;">
        產生時間：{run_ts} ｜ 0050：{latest_0050_date}（{source_0050}）｜ 籌碼：{latest_twse_date} ｜ AI 輔助：{kronos_status}
      </p>
    </div>

    <div style="padding:16px 26px; background:#f8fafc; border-bottom:1px solid #e2e8f0;">
      <div style="padding:12px 16px; background:#ffffff; border:1px solid #e2e8f0; border-left:6px solid {gate_color}; border-radius:6px; margin-bottom:12px;">
        <div style="font-size:16px; font-weight:700; color:{gate_color}; margin-bottom:4px;">{gate_title}</div>
        <div style="font-size:13px; color:#334155;">{gate_note}</div>
      </div>

      <!-- 盤前隔夜風控儀表板（台指期全＋費半＋TSM ADR＋VIX） -->
      <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:8px;">
        🌃 盤前隔夜風控儀表板（夜盤 ≤ -1.5% 或費半／TSM ≤ -2.5% 自動暫緩開盤進場）
      </div>
      <table style="width:100%; border-collapse:separate; border-spacing:6px 6px; margin:0 -6px; table-layout:fixed;">
        <tr>
          <td style="width:50%; background:#ffffff; border:1px solid #e2e8f0; border-top:3px solid {tx_color}; border-radius:6px; padding:9px; vertical-align:top;">
            <div style="font-size:10.5px; color:#64748b;">台指期全（近月日／夜盤）</div>
            <div style="font-size:12px; font-weight:700; color:{tx_color}; margin:3px 0;">{tx_title}</div>
            <div style="font-size:10.5px; color:#475569;">{tx_detail}</div>
          </td>
          <td style="width:50%; background:#ffffff; border:1px solid #e2e8f0; border-top:3px solid {sox_color}; border-radius:6px; padding:9px; vertical-align:top;">
            <div style="font-size:10.5px; color:#64748b;">費城半導體 (^SOX)</div>
            <div style="font-size:12px; font-weight:700; color:{sox_color}; margin:3px 0;">{sox_title}</div>
            <div style="font-size:10.5px; color:#475569;">{sox_detail}</div>
          </td>
        </tr>
        <tr>
          <td style="width:50%; background:#ffffff; border:1px solid #e2e8f0; border-top:3px solid {tsm_color}; border-radius:6px; padding:9px; vertical-align:top;">
            <div style="font-size:10.5px; color:#64748b;">台積電 ADR (TSM)</div>
            <div style="font-size:12px; font-weight:700; color:{tsm_color}; margin:3px 0;">{tsm_title}</div>
            <div style="font-size:10.5px; color:#475569;">{tsm_detail}</div>
          </td>
          <td style="width:50%; background:#ffffff; border:1px solid #e2e8f0; border-top:3px solid {vix_color}; border-radius:6px; padding:9px; vertical-align:top;">
            <div style="font-size:10.5px; color:#64748b;">恐慌情緒 (^VIX)</div>
            <div style="font-size:12px; font-weight:700; color:{vix_color}; margin:3px 0;">{vix_title}</div>
            <div style="font-size:10.5px; color:#475569;">{vix_detail}</div>
          </td>
        </tr>
      </table>
    </div>

    <div style="padding:14px 14px;">
      <div style="font-size:13.5px; font-weight:700; color:#0f172a; margin-bottom:8px;">
        🎯 今日盤前短線 Top {MAX_PICKS} 滿編訊號
      </div>
      <table style="width:100%; border-collapse:collapse; table-layout:fixed; font-size:11px; line-height:1.4;">
        <thead>
          <tr style="background:#e2e8f0; color:#1e293b;">
            <th style="width:28%; padding:7px 4px; text-align:left;">標的／訊號</th>
            <th style="width:26%; padding:7px 4px; text-align:right;">收盤／買進</th>
            <th style="width:22%; padding:7px 4px; text-align:right;">停利／停損</th>
            <th style="width:24%; padding:7px 4px; text-align:right;">AI／籌碼／股數</th>
          </tr>
        </thead>
        <tbody>
          {table_body}
        </tbody>
      </table>
      <div style="margin-top:8px; padding:8px 10px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; font-size:10.5px; color:#475569; line-height:1.6;">
        <strong>v4.0 10 年 PIT 實證正期望訊號定義（已淘汰負期望追價 B/C/K）：</strong><br>
        <strong>W2</strong> 強勢股近 5 日淺回檔（相對 0050 強勢 RS60 &gt; 0、Skip-5 動能 &gt; 10%、低乖離）<br>
        <strong>M2</strong> 風險調整 Skip-5 品質動能領頭羊（趨勢平滑度 R² ÷ 60 日波動率 ＋ 營收正成長）
      </div>
    </div>
{holdings_section_html}
    <div style="padding:14px 20px; background:#f1f5f9; border-top:1px solid #e2e8f0; font-size:11.5px; color:#475569; line-height:1.6;">
      <strong>盤前短線與持股風控鐵律（v4.0 放寬停損利＋去重複實證版｜已剔除土洋對作 {skipped_foreign_dump} 檔、當沖≥45% {skipped_daytrade} 檔、借券費率≥3% {skipped_lendfee} 檔、高相關 {skipped_corr} 檔）：</strong><br>
      1. <strong>兩段式動態倉位：</strong>0050 站穩月季線且波動 &lt; 18% 為滿倉（4 檔 × 2.5 萬）；守季線但破月線或波動 18%～25% 自動降為<strong>防禦半倉（4 檔 × 1.25 萬）</strong>；破季線或波動 ≥ 25%／隔夜重挫轉 0 股觀察，跳空逾 +3.0% 不追（{night_shift_label}）。<br>
      2. <strong>放寬停損利與移動停利：</strong>嚴守「收盤跌破 <strong>-10%</strong> 隔日開盤硬停損」（取代過緊 -7% 洗盤）；取消 +8% 硬停利截斷，改採「參考停利 <strong>+16%</strong>（3 ATR）＋ 帳面收盤漲逾 <strong>+12%</strong> 啟動、自收盤高點回撤 <strong>6%</strong> 移動停利」。<br>
      3. <strong>10 日 Top-10 續榜展期與大盤防禦：</strong>滿 <strong>10 個真實交易日</strong>若仍在合格前 10 名且大盤開放，免雙重稅費滑價續抱；若 0050 跌破季線 -1.5% 緩衝帶則觸發全面防禦出場。
    </div>
  </div>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")

    payload = {
        "generated_at_tw": now_tw.strftime("%Y-%m-%d %H:%M:%S"),
        "latest_0050_date": latest_0050_date,
        "latest_twse_date": latest_twse_date,
        "market_mode": market_mode,
        "watch_only": watch_only,
        "vol10_ann_pct": vol10_0_pct,
        "high_vol_guard": high_vol_guard,
        "gate_title": gate_title,
        "kronos_status": kronos_status,
        "tdcc_date": tdcc_date or "未取得",
        "skipped_daytrade": skipped_daytrade,
        "skipped_lendfee": skipped_lendfee,
        "overnight": overnight,
        "signal_count": len(csv_records),
        "has_active_signals": (len(csv_records) > 0 and not watch_only),
        "rollover_top10_codes": rollover_top10_codes,
        "signals": csv_records,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已匯出：{csv_path.name}、{json_path.name} 與 {html_path.name}")
    return payload


if __name__ == "__main__":
    run_short_term_scanner()
