import datetime
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# 1. 架構 1 核心參數設定（50% 0050 遲滯擇時 + 50% 龍頭動能營收 Top 4｜v4.5 Skip-5 去過度擬合實證版）
# ==========================================
TOTAL_BUDGET = 100000            # 總預算（新台幣 10 萬元）
CORE_RATIO = 0.50                # 核心部位：0050 擇時（50%）
SAT_RATIO = 0.50                 # 衛星部位：龍頭動能＋持續營收（50%）
TOP_N = 4                        # 滿倉期衛星最多持股檔數（10 萬本金零股最優解；半倉期自動縮為 Top 2）
RANK_BUFFER_HOLD_N = 10          # v4.4/v4.5：換股緩衝放寬至前 10 名續抱（降低零股來回 0.88% 稅費滑價摩擦）
SKIP_RECENT_DAYS = 5             # v4.5：動能計算剔除近 5 個交易日短線反轉噪音（10 年 PIT 實證 CAGR 升至 +21.34%、MDD 降至 -31.33%、2022 熊市僅 -1.6%）
TREND_R2_SUBWEIGHT = 0.25        # v4.3/v4.5：60 日趨勢平滑度 R² 佔動能子權重（保守維持 0.25，拒絕事後追高調參）
SWITCH_HYST_PCT = 0.015          # v4.4/v4.5：0050 均線 ±1.5% 防洗盤遲滯帶（10 年實證將 2018 震盪虧損砍半、MDD 壓至 -31.3%）
HISTORY_DIR = "history"          # 歷史選股快照資料夾（供讀取上期持股）
LONG_TERM_HOLDINGS_FILE = "long_term_holdings.csv"  # 真實長線持股紀錄檔（優先作為換股緩衝與再平衡對帳依據）
REBALANCE_MIN_DELTA_TWD = 3000   # 續抱微調門檻（差額 < 3,000 元免動，節省零股手續費與稅金）

LEADER_POOL_SIZE = 180           # v4.2b：真總市值龍頭池（上市櫃總市值前 180 大）
SHORTLIST_N = 90                 # 送入還原日 K 精算 20 日均量與 60/120 日動能之上限
MIN_DAY_VAL_PRE = 50_000_000     # 初篩單日最低成交金額：5,000 萬元
MIN_AVG_VAL_20 = 100_000_000     # 精篩近 20 日平均成交金額：1 億元（剔除一日行情冷門股）
MAX_PE = 80.0                    # 容許高成長龍頭股之本益比上限
MAX_BIAS_60 = 0.35               # 避開末升段過熱：60 日乖離率上限 35%
MAX_PAIR_CORR = 0.75             # 族群分散：60 日日報酬相關係數上限
DISASTER_SL_PCT = 0.20           # 極端黑天鵝災難底線參考（非盤中緊停損）
TRUST_LOOKBACK_DAYS = 5          # v4.1：投信籌碼採近 5 個交易日累計，供報表透明展示與極端融資保護豁免
YF_MAX_WORKERS = 6               # Yahoo 報價併發抓取執行緒數

# v4.4：FinMind 深度品質與極端融資失控保護（放寬一般多頭融資門檻，消除月頻過度剔除之 -3.03% 拖累）
FINMIND_API_URL = "https://api.finmindtrade.com/api/v4/data"
FINMIND_AUDIT_TOP_N = 20         # 僅對最終排名前 20 名執行 FinMind 體檢（<= 60 次請求，遠低於免費上限）
MAX_MARGIN_CHG_10D = 60.0        # 僅在無投信買超且近 10 日融資極端暴衝 > 60% 時剔除
MAX_MARGIN_USAGE_PCT = 60.0      # 僅在無投信買超且融資使用率 > 60% 極度擁擠時剔除

# v4.4 去過度擬合雙主力因子權重（移除 4 年月頻負 IC -0.0167 之投信 5 日線性追高權重；Walk-Forward 樣本外 Sharpe 1.90、MDD -16.6%）
WEIGHTS = {
    "mom": 0.60,                 # 品質動能（75% 60/120日複合漲幅 ＋ 25% 60日對數趨勢 R²）
    "rev": 0.40,                 # 持續營收成長（當月 YoY 60% + 累計 YoY 40%，2021 景氣輪動年關鍵保護因子）
    "trust": 0.00,               # 投信近 5 日買超改為報表參考與融資豁免依據，不再線性加權追高作帳股
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

from core.config import load_dotenv_file as _core_load_dotenv_file

BASE_DIR = Path(__file__).resolve().parent

_YF_SESSION = requests.Session()
_YF_SESSION.headers.update(HEADERS)

_FM_SESSION = requests.Session()
_FM_SESSION.headers.update(HEADERS)


def load_dotenv_file(env_path: Path | None = None) -> None:
    """輕量載入專案根目錄 .env 檔案（統一委派 core.config，避免重複實作）"""
    _core_load_dotenv_file(env_path or (BASE_DIR / ".env"))


# ==========================================
# 2. 通用工具函式（含連線重試、Yahoo v8、FinMind 與台股檔位計算）
# ==========================================
def fetch_json(url: str, retries: int = 3, delay: int = 3):
    """帶自動重試機制的 JSON 抓取工具"""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=25)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as e:
            last_err = e
            print(f"  [重試 {attempt}/{retries}] 抓取失敗：{url} -> {e}")
            if attempt < retries:
                time.sleep(delay)
    raise last_err


def fetch_finmind_dataset(dataset: str, data_id: str, start_date: str, retries: int = 2) -> list[dict]:
    """透過 FinMind v4 REST API 抓取單一標的資料集（自動帶入 FINMIND_TOKEN）"""
    token = os.environ.get("FINMIND_TOKEN", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    params = {
        "dataset": dataset,
        "data_id": str(data_id).strip(),
        "start_date": start_date,
    }
    for attempt in range(retries):
        try:
            resp = _FM_SESSION.get(FINMIND_API_URL, headers=headers, params=params, timeout=15)
            if resp.status_code == 200:
                payload = resp.json()
                if payload.get("msg") == "success":
                    return payload.get("data") or []
            elif resp.status_code == 402:
                # 觸及限流時立即停止重試
                return []
        except Exception:
            pass
        if attempt < retries - 1:
            time.sleep(0.6)
    return []


def to_num(series: pd.Series) -> pd.Series:
    """將含逗號與正負號的文字欄位安全轉為數值"""
    return pd.to_numeric(
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("+", "", regex=False)
        .str.strip(),
        errors="coerce",
    )


def find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    """尋找必要欄位（支援官方 API 多種欄位命名）"""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"找不到預期欄位 {candidates}，目前欄位為：{list(df.columns)}")


def find_col_optional(df: pd.DataFrame, candidates: list[str]):
    """尋找選用欄位，找不到則回傳 None"""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def parse_par_value(val) -> float:
    """解析上市櫃公司每股面額字串（例如「新台幣 10.0000元」），無法辨識時預設 10.0 元"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 10.0
    m = re.search(r"(\d+(?:\.\d+)?)", str(val).replace(",", ""))
    if m:
        parsed = float(m.group(1))
        if 0.01 <= parsed <= 1000.0:
            return parsed
    return 10.0


def extract_ohlcv(hist: pd.DataFrame) -> pd.DataFrame:
    """相容新版 yfinance MultiIndex，統一轉為單層 Open/High/Low/Close/Volume"""
    if hist is None or hist.empty:
        return pd.DataFrame()
    out = pd.DataFrame(index=hist.index)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in hist.columns:
            val = hist[col]
            if isinstance(val, pd.DataFrame):
                out[col] = pd.to_numeric(val.iloc[:, 0], errors="coerce")
            else:
                out[col] = pd.to_numeric(val, errors="coerce")
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    return out.dropna(subset=["Close"])


def fetch_yahoo_chart_direct(ticker: str, period: str = "1y", retries: int = 3) -> pd.DataFrame:
    """透過 Yahoo Finance v8 Chart API 抓取還原收盤價（adjclose）與成交量，避開 curl_cffi DNS 逾時"""
    encoded = quote(ticker, safe="")
    urls = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?range={period}&interval=1d",
        f"https://query2.finance.yahoo.com/v8/finance/chart/{encoded}?range={period}&interval=1d",
    ]
    for attempt in range(retries):
        url = urls[attempt % len(urls)]
        try:
            resp = _YF_SESSION.get(url, timeout=12)
            if resp.status_code != 200:
                time.sleep(0.4)
                continue
            payload = resp.json()
            results = payload.get("chart", {}).get("result")
            if not results:
                return pd.DataFrame()
            res = results[0]
            timestamps = res.get("timestamp")
            if not timestamps:
                return pd.DataFrame()
            indicators = res.get("indicators", {})
            quote_list = indicators.get("quote") or [{}]
            q = quote_list[0]
            adj_list = indicators.get("adjclose") or []
            adj_close = adj_list[0].get("adjclose") if adj_list else None
            raw_close = q.get("close")
            close_vals = adj_close if (adj_close and any(v is not None for v in adj_close)) else raw_close
            if not close_vals:
                return pd.DataFrame()

            tz_name = res.get("meta", {}).get("exchangeTimezoneName", "Asia/Taipei")
            idx = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(tz_name).normalize().tz_localize(None)
            raw_c_s = pd.to_numeric(raw_close, errors="coerce") if raw_close else pd.to_numeric(close_vals, errors="coerce")
            adj_c_s = pd.to_numeric(close_vals, errors="coerce")
            # 以 adjclose / raw_close 比例同步還原 Open / High / Low，避免除權息與分割造成開高低與收盤價失真
            adj_ratio = np.where((raw_c_s > 0) & np.isfinite(raw_c_s) & np.isfinite(adj_c_s), adj_c_s / raw_c_s, 1.0)
            df = pd.DataFrame(
                {
                    "Open": pd.to_numeric(q.get("open"), errors="coerce") * adj_ratio,
                    "High": pd.to_numeric(q.get("high"), errors="coerce") * adj_ratio,
                    "Low": pd.to_numeric(q.get("low"), errors="coerce") * adj_ratio,
                    "Close": adj_c_s,
                    "Volume": pd.to_numeric(q.get("volume"), errors="coerce"),
                },
                index=idx,
            )
            df = df.dropna(subset=["Close"])
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if not df.empty:
                return df
        except Exception:
            if attempt < retries - 1:
                time.sleep(0.5)
    return pd.DataFrame()


def fetch_ohlcv_retry(ticker: str, period: str = "1y", retries: int = 3) -> pd.DataFrame:
    """優先使用高速 Yahoo v8 Chart API 取得還原日 K，失敗時自動降級使用 yfinance"""
    df = fetch_yahoo_chart_direct(ticker, period=period, retries=retries)
    if not df.empty:
        return df
    for _ in range(1, max(2, retries)):
        try:
            raw = yf.download(ticker, period=period, progress=False, auto_adjust=True, threads=False)
            df = extract_ohlcv(raw)
            if not df.empty:
                return df
        except Exception:
            pass
        time.sleep(1.0)
    return pd.DataFrame()


def fetch_ohlcv_batch(tickers: list[str], period: str = "1y", max_workers: int = YF_MAX_WORKERS) -> dict[str, pd.DataFrame]:
    """多執行緒連線池批次抓取多檔還原日 K 線（單檔約 0.15 秒，大幅提速且穩定）"""
    result: dict[str, pd.DataFrame] = {}
    unique_tickers = list(dict.fromkeys(tickers))
    if not unique_tickers:
        return result

    with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_tickers))) as pool:
        future_map = {
            pool.submit(fetch_yahoo_chart_direct, tk, period, 3): tk
            for tk in unique_tickers
        }
        for fut in as_completed(future_map):
            tk = future_map[fut]
            try:
                df_tk = fut.result()
                if not df_tk.empty:
                    result[tk] = df_tk
            except Exception:
                continue

    return result


def sync_0050_with_finmind(df0050: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """v4.2b：使用 FinMind TaiwanStockPrice 補齊 0050.TW 尾端最新交易日，解決 Yahoo 報價延遲"""
    if df0050 is None or df0050.empty:
        return df0050, "Yahoo"
    last_yf_dt = pd.to_datetime(df0050.index.max())
    start_str = (last_yf_dt - datetime.timedelta(days=5)).strftime("%Y-%m-%d")
    rows = fetch_finmind_dataset("TaiwanStockPrice", "0050", start_str)
    if not rows:
        return df0050, "Yahoo"

    new_rows = []
    for r in rows:
        dt = pd.to_datetime(r.get("date"))
        close_v = pd.to_numeric(r.get("close"), errors="coerce")
        if dt > last_yf_dt and pd.notna(close_v) and close_v > 0:
            new_rows.append(
                {
                    "Date": dt,
                    "Open": float(pd.to_numeric(r.get("open"), errors="coerce") or close_v),
                    "High": float(pd.to_numeric(r.get("max"), errors="coerce") or close_v),
                    "Low": float(pd.to_numeric(r.get("min"), errors="coerce") or close_v),
                    "Close": float(close_v),
                    "Volume": float(pd.to_numeric(r.get("Trading_Volume"), errors="coerce") or 0.0),
                }
            )
    if not new_rows:
        return df0050, "Yahoo（已同步）"

    add_df = pd.DataFrame(new_rows).set_index("Date")
    merged = pd.concat([df0050, add_df]).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    synced_dt = merged.index.max().strftime("%Y-%m-%d")
    print(f"  [0050 同步] 已透過 FinMind 補齊 {len(new_rows)} 個最新交易日（最新至 {synced_dt}，收盤 {float(merged['Close'].iloc[-1]):.2f}）")
    return merged, f"Yahoo＋FinMind補齊至 {synced_dt}"


def round_tw_tick(price: float, is_etf: bool = False) -> float:
    """依台股合法最小升降單位（Tick Size）四捨五入，確保報表建議價可直接掛單"""
    if np.isnan(price) or price <= 0:
        return 0.0
    if is_etf:
        tick = 0.01 if price < 50.0 else 0.05
    else:
        if price < 10.0:
            tick = 0.01
        elif price < 50.0:
            tick = 0.05
        elif price < 100.0:
            tick = 0.1
        elif price < 500.0:
            tick = 0.5
        elif price < 1000.0:
            tick = 1.0
        else:
            tick = 5.0
    rounded = round(round(price / tick) * tick, 2)
    return float(rounded)


def format_tw_price(price: float, is_etf: bool = False) -> str:
    """格式化台股價格顯示（依價位自動決定小數位數）"""
    p = round_tw_tick(price, is_etf=is_etf)
    if not is_etf and p >= 500.0:
        return f"{int(round(p))}"
    if not is_etf and p >= 50.0:
        return f"{p:.1f}"
    return f"{p:.2f}"


def compute_atr14(ohlcv: pd.DataFrame) -> float:
    """計算 14 日真實波幅（ATR14），衡量個股近期真實日內震幅"""
    if ohlcv is None or len(ohlcv) < 15:
        return 0.0
    c = ohlcv["Close"]
    h = ohlcv["High"].fillna(c)
    l = ohlcv["Low"].fillna(c)
    prev_c = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    val = float(tr.tail(14).mean())
    return val if not np.isnan(val) else 0.0


def compute_trend_r2_60(close_series: pd.Series) -> float:
    """v4.3：計算近 60 個交易日對數收盤價線性回歸 R²（趨勢平滑度，僅獎勵正斜率多頭趨勢）"""
    s = close_series.dropna().tail(60)
    if len(s) < 60 or (s <= 0).any():
        return 0.0
    y = np.log(s.to_numpy(dtype=float))
    x = np.arange(len(y), dtype=float)
    x_c = x - x.mean()
    y_c = y - y.mean()
    ss_x = float(np.sum(x_c ** 2))
    ss_y = float(np.sum(y_c ** 2))
    cov_xy = float(x_c @ y_c)
    if ss_y <= 1e-12 or cov_xy <= 0.0:
        return 0.0
    return float(np.clip((cov_xy ** 2) / (ss_x * ss_y), 0.0, 1.0))


def calc_suggested_buy_zone(
    close: float,
    ma5: float,
    ma10: float,
    ma20: float,
    ma60: float,
    atr14: float,
    is_etf: bool = False,
) -> dict:
    """依月線乖離分級 × 均線支撐 × ATR14 波動校正，計算合理分批買進區間與參考買價"""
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
) -> dict:
    """依季線過熱乖離（+35%～+50%）× ATR14 波動倍數，計算上檔過熱分批減碼／賣出參考區間。

    設計原則（保留主升段獲利空間，不設過緊的固定停利）：
    - 核心 ETF（0050）：原則依大盤均線開關出場（破季線降半倉、雙破半年線與月線空手），不設固定停利上限。
    - 衛星龍頭股：
      - 下緣（第一批減碼點）：取 max(現價+15%, min(季線×1.35, 現價+25%), 現價+2.5×ATR14)
      - 上緣（過熱分批獲利點）：取 max(下緣×1.10, min(季線×1.50, 現價+40%), 現價+4.5×ATR14)
      - 全面對齊台股合法升降檔位（Tick Size）。
    """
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


# ==========================================
# 3. 免費官方資料：真總市值（股本／面額）、近 5 日投信籌碼、注意／處置股
# ==========================================
def fetch_issued_shares_table() -> pd.DataFrame:
    """從 TWSE/TPEx 官方基本資料取得實收資本額與每股面額，計算全市場總發行股數"""
    frames = []
    try:
        twse_basic = pd.DataFrame(fetch_json("https://openapi.twse.com.tw/v1/opendata/t187ap03_L"))
        if not twse_basic.empty:
            c_col = find_col(twse_basic, ["公司代號"])
            cap_col = find_col(twse_basic, ["實收資本額"])
            par_col = find_col_optional(twse_basic, ["普通股每股面額"])
            par_vals = twse_basic[par_col].apply(parse_par_value) if par_col else pd.Series(10.0, index=twse_basic.index)
            paid_in = to_num(twse_basic[cap_col])
            frames.append(
                pd.DataFrame(
                    {
                        "Code": twse_basic[c_col].astype(str).str.strip(),
                        "SharesIssued": paid_in / par_vals,
                    }
                ).dropna(subset=["SharesIssued"])
            )
    except Exception as e:
        print(f"警告：上市股本資料取得失敗 -> {e}")

    try:
        tpex_basic = pd.DataFrame(fetch_json("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O"))
        if not tpex_basic.empty:
            c_col = find_col(tpex_basic, ["SecuritiesCompanyCode", "公司代號", "Code"])
            cap_col = find_col(tpex_basic, ["Paidin.Capital.NTDollars", "實收資本額"])
            par_col = find_col_optional(tpex_basic, ["普通股每股面額", "ParValue"])
            par_vals = tpex_basic[par_col].apply(parse_par_value) if par_col else pd.Series(10.0, index=tpex_basic.index)
            paid_in = to_num(tpex_basic[cap_col])
            frames.append(
                pd.DataFrame(
                    {
                        "Code": tpex_basic[c_col].astype(str).str.strip(),
                        "SharesIssued": paid_in / par_vals,
                    }
                ).dropna(subset=["SharesIssued"])
            )
    except Exception as e:
        print(f"警告：上櫃股本資料取得失敗 -> {e}")

    if not frames:
        return pd.DataFrame(columns=["Code", "SharesIssued"])
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["Code"])
    return out[out["SharesIssued"] > 0]


def fetch_exchange_alerts() -> tuple[set[str], set[str]]:
    """抓取 TWSE 與 TPEx 官方最新「注意股」與「處置股」代號集合"""
    notice_codes: set[str] = set()
    punish_codes: set[str] = set()
    endpoints = [
        ("https://openapi.twse.com.tw/v1/announcement/notice", ["Code"], notice_codes),
        ("https://openapi.twse.com.tw/v1/announcement/punish", ["Code"], punish_codes),
        ("https://www.tpex.org.tw/openapi/v1/tpex_trading_warning_information", ["SecuritiesCompanyCode", "Code"], notice_codes),
        ("https://www.tpex.org.tw/openapi/v1/tpex_disposal_information", ["SecuritiesCompanyCode", "Code"], punish_codes),
    ]
    for url, code_keys, target_set in endpoints:
        try:
            rows = fetch_json(url, retries=2, delay=2)
            if isinstance(rows, list):
                for item in rows:
                    for ck in code_keys:
                        if item.get(ck):
                            target_set.add(str(item[ck]).strip())
                            break
        except Exception:
            continue
    return notice_codes, punish_codes


def fetch_twse_multiday_chips(lookback_days: int = TRUST_LOOKBACK_DAYS) -> tuple[pd.DataFrame, list[str]]:
    """抓取上市（TWSE T86）近 N 個交易日之累計投信與外資買賣超股數，並回傳有效交易日列表（YYYYMMDD）"""
    empty_df = pd.DataFrame(columns=["Code", "TrustNet", "TrustNet5D", "TrustBuyDays5D", "ForeignNet", "ForeignNet5D"])
    try:
        latest_raw = fetch_json("https://www.twse.com.tw/rwd/zh/fund/T86?response=json&selectType=ALLBUT0999")
    except Exception as e:
        print(f"警告：上市三大法人最新資料取得失敗（略過）-> {e}")
        return empty_df, []

    if not (isinstance(latest_raw, dict) and latest_raw.get("data") and latest_raw.get("fields")):
        return empty_df, []

    latest_date_str = str(latest_raw.get("date", "")).strip()
    if not (len(latest_date_str) == 8 and latest_date_str.isdigit()):
        return empty_df, []

    def parse_t86(raw_json: dict) -> pd.DataFrame:
        df_t86 = pd.DataFrame(raw_json["data"], columns=raw_json["fields"])
        code_c = find_col(df_t86, ["證券代號"])
        foreign_c = find_col(df_t86, ["外陸資買賣超股數(不含外資自營商)", "外資買賣超股數"])
        trust_c = find_col(df_t86, ["投信買賣超股數"])
        return pd.DataFrame(
            {
                "Code": df_t86[code_c].astype(str).str.strip(),
                "ForeignNet": to_num(df_t86[foreign_c]).fillna(0.0),
                "TrustNet": to_num(df_t86[trust_c]).fillna(0.0),
            }
        ).drop_duplicates(subset=["Code"])

    daily_frames: list[tuple[str, pd.DataFrame]] = [(latest_date_str, parse_t86(latest_raw))]
    anchor_dt = datetime.datetime.strptime(latest_date_str, "%Y%m%d").date()

    for offset in range(1, 15):
        if len(daily_frames) >= lookback_days:
            break
        cand_dt = anchor_dt - datetime.timedelta(days=offset)
        if cand_dt.weekday() >= 5:
            continue
        ymd = cand_dt.strftime("%Y%m%d")
        try:
            raw_d = fetch_json(
                f"https://www.twse.com.tw/rwd/zh/fund/T86?response=json&date={ymd}&selectType=ALLBUT0999",
                retries=2,
                delay=2,
            )
            if isinstance(raw_d, dict) and raw_d.get("stat") == "OK" and raw_d.get("data") and raw_d.get("fields"):
                daily_frames.append((ymd, parse_t86(raw_d)))
        except Exception:
            continue
        time.sleep(0.25)

    valid_dates = [d for d, _ in daily_frames]
    latest_df = daily_frames[0][1].copy()
    stacked = pd.concat([df for _, df in daily_frames], ignore_index=True)
    agg = stacked.groupby("Code", as_index=False).agg(
        TrustNet5D=("TrustNet", "sum"),
        TrustBuyDays5D=("TrustNet", lambda s: int((s > 0).sum())),
        ForeignNet5D=("ForeignNet", "sum"),
    )
    out = latest_df.merge(agg, on="Code", how="outer")
    out["TrustNet"] = out["TrustNet"].fillna(0.0)
    out["ForeignNet"] = out["ForeignNet"].fillna(0.0)
    out["TrustNet5D"] = out["TrustNet5D"].fillna(0.0)
    out["ForeignNet5D"] = out["ForeignNet5D"].fillna(0.0)
    out["TrustBuyDays5D"] = out["TrustBuyDays5D"].fillna(0).astype(int)
    return out, valid_dates


def fetch_tpex_multiday_chips(valid_dates_ymd: list[str], tpex_base: str) -> pd.DataFrame:
    """抓取上櫃（TPEx）近 N 個交易日累計投信與外資買賣超股數；失敗時降級為 OpenAPI 單日"""
    empty_df = pd.DataFrame(columns=["Code", "TrustNet", "TrustNet5D", "TrustBuyDays5D", "ForeignNet", "ForeignNet5D"])
    daily_frames: list[pd.DataFrame] = []

    for ymd in valid_dates_ymd:
        date_slash = f"{ymd[:4]}/{ymd[4:6]}/{ymd[6:8]}"
        url = f"https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade?type=Daily&sect=EW&date={date_slash}&response=json"
        try:
            raw = fetch_json(url, retries=2, delay=2)
            tables = raw.get("tables") if isinstance(raw, dict) else None
            if tables and tables[0].get("data"):
                rows = tables[0]["data"]
                parsed = [
                    {
                        "Code": str(r[0]).strip(),
                        "ForeignNet": r[4],
                        "TrustNet": r[13],
                    }
                    for r in rows
                    if len(r) >= 14
                ]
                if parsed:
                    df_d = pd.DataFrame(parsed)
                    df_d["ForeignNet"] = to_num(df_d["ForeignNet"]).fillna(0.0)
                    df_d["TrustNet"] = to_num(df_d["TrustNet"]).fillna(0.0)
                    daily_frames.append(df_d.drop_duplicates(subset=["Code"]))
        except Exception:
            continue
        time.sleep(0.25)

    if daily_frames:
        latest_df = daily_frames[0].copy()
        stacked = pd.concat(daily_frames, ignore_index=True)
        agg = stacked.groupby("Code", as_index=False).agg(
            TrustNet5D=("TrustNet", "sum"),
            TrustBuyDays5D=("TrustNet", lambda s: int((s > 0).sum())),
            ForeignNet5D=("ForeignNet", "sum"),
        )
        out = latest_df.merge(agg, on="Code", how="outer")
        out["TrustNet"] = out["TrustNet"].fillna(0.0)
        out["ForeignNet"] = out["ForeignNet"].fillna(0.0)
        out["TrustNet5D"] = out["TrustNet5D"].fillna(0.0)
        out["ForeignNet5D"] = out["ForeignNet5D"].fillna(0.0)
        out["TrustBuyDays5D"] = out["TrustBuyDays5D"].fillna(0).astype(int)
        return out

    try:
        df_tc = pd.DataFrame(fetch_json(f"{tpex_base}/tpex_3insti_daily_trading"))
        if not df_tc.empty:
            c_col = find_col(df_tc, ["SecuritiesCompanyCode", "Code", "代號"])
            f_col = find_col(
                df_tc,
                [
                    "Foreign Investors include Mainland Area Investors (Foreign Dealers excluded)-Difference",
                    "ForeignInvestorsInclude MainlandAreaInvestors-Difference",
                    "ForeignInvestorsincludeMainlandAreaInvestorsDifference",
                    "ForeignNet",
                    "外資及陸資(不含外資自營商)-買賣超股數",
                ],
            )
            t_col = find_col(
                df_tc,
                [
                    "SecuritiesInvestmentTrustCompanies-Difference",
                    "SecuritiesInvestmentTrustCompaniesDifference",
                    "TrustNet",
                    "投信-買賣超股數",
                ],
            )
            fb = pd.DataFrame(
                {
                    "Code": df_tc[c_col].astype(str).str.strip(),
                    "ForeignNet": to_num(df_tc[f_col]).fillna(0.0),
                    "TrustNet": to_num(df_tc[t_col]).fillna(0.0),
                }
            ).drop_duplicates(subset=["Code"])
            fb["TrustNet5D"] = fb["TrustNet"]
            fb["ForeignNet5D"] = fb["ForeignNet"]
            fb["TrustBuyDays5D"] = (fb["TrustNet"] > 0).astype(int)
            return fb
    except Exception as ce:
        print(f"警告：上櫃三大法人資料取得失敗（略過）-> {ce}")

    return empty_df


# ==========================================
# 4. FinMind 第三階段深度體檢（季報獲利品質、近 4 季現金流、10 日融資變化）
# ==========================================
def audit_single_stock_finmind(code: str) -> dict:
    """透過 FinMind 免費 API 取得單一候選股之最新季報、現金流（TTM）與近 10 日融資變化"""
    today = datetime.date.today()
    fin_start = (today - datetime.timedelta(days=560)).strftime("%Y-%m-%d")
    margin_start = (today - datetime.timedelta(days=35)).strftime("%Y-%m-%d")

    out = {
        "Code": code,
        "FinQuarter": None,
        "EPSLatest": np.nan,
        "GrossMarginPct": np.nan,
        "OpMarginPct": np.nan,
        "CFO_TTM_B": np.nan,
        "MarginChg10DPct": np.nan,
        "MarginUsagePct": np.nan,
        "FinMindOK": False,
    }

    # 1) 季報損益表：最新一季 EPS、毛利率、營業利益率
    fin_rows = fetch_finmind_dataset("TaiwanStockFinancialStatements", code, fin_start)
    if fin_rows:
        out["FinMindOK"] = True
        by_date: dict[str, dict[str, float]] = {}
        for r in fin_rows:
            d = str(r.get("date", ""))
            t = str(r.get("type", ""))
            v = pd.to_numeric(r.get("value"), errors="coerce")
            if d and t and pd.notna(v):
                by_date.setdefault(d, {})[t] = float(v)
        if by_date:
            latest_q = max(by_date.keys())
            q_map = by_date[latest_q]
            out["FinQuarter"] = latest_q
            if "EPS" in q_map:
                out["EPSLatest"] = q_map["EPS"]
            rev = q_map.get("Revenue", 0.0)
            if rev and rev > 0:
                if "GrossProfit" in q_map:
                    out["GrossMarginPct"] = (q_map["GrossProfit"] / rev) * 100.0
                if "OperatingIncome" in q_map:
                    out["OpMarginPct"] = (q_map["OperatingIncome"] / rev) * 100.0

    # 2) 現金流量表：計算近 4 季累計營業現金流（處理台股季報累計 YTD 特性）
    cf_rows = fetch_finmind_dataset("TaiwanStockCashFlowsStatement", code, fin_start)
    if cf_rows:
        out["FinMindOK"] = True
        cfo_by_date: dict[str, float] = {}
        for r in cf_rows:
            if r.get("type") == "CashFlowsFromOperatingActivities":
                d = str(r.get("date", ""))
                v = pd.to_numeric(r.get("value"), errors="coerce")
                if d and pd.notna(v):
                    cfo_by_date[d] = float(v)
        if cfo_by_date:
            latest_cf_dt = max(cfo_by_date.keys())
            latest_val = cfo_by_date[latest_cf_dt]
            year = int(latest_cf_dt[:4])
            mmdd = latest_cf_dt[5:]
            prev_fy = f"{year - 1}-12-31"
            prev_same = f"{year - 1}-{mmdd}"
            if mmdd == "12-31":
                cfo_ttm = latest_val
            elif prev_fy in cfo_by_date and prev_same in cfo_by_date:
                cfo_ttm = latest_val + cfo_by_date[prev_fy] - cfo_by_date[prev_same]
            else:
                cfo_ttm = latest_val
            out["CFO_TTM_B"] = cfo_ttm / 1e8

    # 3) 融資融券表：近 10 個交易日融資餘額變化率與融資使用率
    mg_rows = fetch_finmind_dataset("TaiwanStockMarginPurchaseShortSale", code, margin_start)
    if mg_rows:
        out["FinMindOK"] = True
        mg_df = pd.DataFrame(mg_rows)
        if not mg_df.empty and "MarginPurchaseTodayBalance" in mg_df.columns:
            mg_df = mg_df.sort_values("date").reset_index(drop=True)
            bals = pd.to_numeric(mg_df["MarginPurchaseTodayBalance"], errors="coerce").dropna()
            lims = pd.to_numeric(mg_df.get("MarginPurchaseLimit"), errors="coerce").dropna()
            if not bals.empty:
                curr_bal = float(bals.iloc[-1])
                if not lims.empty and float(lims.iloc[-1]) > 0:
                    out["MarginUsagePct"] = (curr_bal / float(lims.iloc[-1])) * 100.0
                if len(bals) >= 2:
                    ref_idx = max(0, len(bals) - 11)
                    prev_bal = float(bals.iloc[ref_idx])
                    # 僅在融資基期達 100 張以上時計算增幅，避免極低基期（如 2 張變 5 張）誤判
                    if prev_bal >= 100.0:
                        out["MarginChg10DPct"] = (curr_bal / prev_bal - 1.0) * 100.0
                    else:
                        out["MarginChg10DPct"] = 0.0

    return out


def audit_candidates_with_finmind(codes: list[str]) -> pd.DataFrame:
    """併發對排名前段候選股執行 FinMind 財報、現金流與融資深度體檢"""
    if not codes:
        return pd.DataFrame(columns=["Code"])
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(audit_single_stock_finmind, c): c for c in codes}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception:
                continue
    return pd.DataFrame(results) if results else pd.DataFrame(columns=["Code"])


def fetch_tdcc_major_holders() -> tuple[dict[str, dict[str, float]], str]:
    """透過集保結算所（TDCC）官方免費 OpenData 取得全市場最新 400 張／1,000 張大戶持股比例"""
    import csv
    import io

    url = "https://opendata.tdcc.com.tw/getOD.ashx?id=1-5"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        if resp.status_code != 200 or not resp.text:
            return {}, ""
        resp.encoding = "utf-8-sig"
        reader = csv.reader(io.StringIO(resp.text))
        _header = next(reader, None)

        holder_map: dict[str, dict[str, float]] = {}
        latest_raw_dt = ""
        for row in reader:
            if len(row) < 6:
                continue
            dt_s = row[0].strip()
            code = row[1].strip()
            lvl = row[2].strip()
            if lvl not in ("12", "13", "14", "15"):
                continue
            if not latest_raw_dt and len(dt_s) == 8 and dt_s.isdigit():
                latest_raw_dt = dt_s
            try:
                pct = float(row[5].strip())
            except ValueError:
                continue
            entry = holder_map.setdefault(code, {"big400_pct": 0.0, "big1000_pct": 0.0})
            entry["big400_pct"] += pct
            if lvl == "15":
                entry["big1000_pct"] = pct

        for entry in holder_map.values():
            entry["big400_pct"] = round(entry["big400_pct"], 1)
            entry["big1000_pct"] = round(entry["big1000_pct"], 1)

        tdcc_date = (
            f"{latest_raw_dt[:4]}-{latest_raw_dt[4:6]}-{latest_raw_dt[6:8]}"
            if len(latest_raw_dt) == 8
            else ""
        )
        return holder_map, tdcc_date
    except Exception as e:
        print(f"  [TDCC 提示] 集保大戶表暫時無法取得（安全降級略過）：{e}")
        return {}, ""


def _audit_single_short_chips_finmind(code: str, ohlcv_df: pd.DataFrame | None) -> dict:
    """透過 FinMind 免費 API 一次取得短線候選股之 10 日融資變化、最新 1 日當沖比（%）與近 5 日加權借券費率（%）"""
    today = datetime.date.today()
    margin_start = (today - datetime.timedelta(days=35)).strftime("%Y-%m-%d")
    start_s = (today - datetime.timedelta(days=18)).strftime("%Y-%m-%d")
    out = {
        "Code": code,
        "MarginChg10DPct": np.nan,
        "DayTradePct": np.nan,
        "LendFee5DPct": np.nan,
    }

    # 1) 近 10 個交易日融資餘額變化率（%）
    mg_rows = fetch_finmind_dataset("TaiwanStockMarginPurchaseShortSale", code, margin_start)
    if mg_rows:
        mg_df = pd.DataFrame(mg_rows)
        if not mg_df.empty and "MarginPurchaseTodayBalance" in mg_df.columns:
            mg_df = mg_df.sort_values("date").reset_index(drop=True)
            bals = pd.to_numeric(mg_df["MarginPurchaseTodayBalance"], errors="coerce").dropna()
            if len(bals) >= 2:
                curr_bal = float(bals.iloc[-1])
                prev_bal = float(bals.iloc[max(0, len(bals) - 11)])
                out["MarginChg10DPct"] = (curr_bal / prev_bal - 1.0) * 100.0 if prev_bal >= 100.0 else 0.0

    # 2) 最新 1 日當沖比（當沖成交股數 / 當日總成交股數）
    dt_rows = fetch_finmind_dataset("TaiwanStockDayTrading", code, start_s)
    if dt_rows and ohlcv_df is not None and not ohlcv_df.empty and "Volume" in ohlcv_df.columns:
        dt_df = pd.DataFrame(dt_rows)
        if not dt_df.empty and "date" in dt_df.columns and "Volume" in dt_df.columns:
            dt_df["Volume"] = pd.to_numeric(dt_df["Volume"], errors="coerce")
            dt_df = dt_df.dropna(subset=["Volume"]).sort_values("date")
            if not dt_df.empty:
                latest_dt = str(dt_df["date"].iloc[-1])
                dt_vol = float(dt_df[dt_df["date"] == latest_dt]["Volume"].sum())
                # 優先對應同日期成交量；若日期微幅落差則取最近一日成交量
                tot_vol = np.nan
                try:
                    idx_dates = pd.to_datetime(ohlcv_df.index).strftime("%Y-%m-%d")
                    matches = ohlcv_df.loc[idx_dates == latest_dt, "Volume"]
                    if not matches.empty:
                        tot_vol = float(matches.iloc[-1])
                    else:
                        tot_vol = float(ohlcv_df["Volume"].iloc[-1])
                except Exception:
                    tot_vol = float(ohlcv_df["Volume"].iloc[-1])
                if np.isfinite(tot_vol) and tot_vol > 0:
                    out["DayTradePct"] = round(min(100.0, max(0.0, (dt_vol / tot_vol) * 100.0)), 1)

    # 2) 近 5 個有借券紀錄交易日之成交量加權平均借券費率（%）
    lend_rows = fetch_finmind_dataset("TaiwanStockSecuritiesLending", code, start_s)
    if lend_rows:
        ldf = pd.DataFrame(lend_rows)
        if not ldf.empty and {"date", "volume", "fee_rate"}.issubset(ldf.columns):
            ldf["volume"] = pd.to_numeric(ldf["volume"], errors="coerce").fillna(0.0)
            ldf["fee_rate"] = pd.to_numeric(ldf["fee_rate"], errors="coerce").fillna(0.0)
            ldf = ldf[ldf["volume"] > 0]
            if not ldf.empty:
                ldf["vf"] = ldf["volume"] * ldf["fee_rate"]
                daily = ldf.groupby("date")[["volume", "vf"]].sum().sort_index().tail(5)
                tot_v = float(daily["volume"].sum())
                if tot_v > 0:
                    out["LendFee5DPct"] = round(float(daily["vf"].sum() / tot_v), 2)

    return out


def audit_short_term_chips_finmind(
    codes: list[str],
    ohlcv_map: dict[str, pd.DataFrame],
) -> dict[str, dict]:
    """併發查詢短線前段候選股之當沖比與借券費率（<= 20 檔約 40 次免費請求）"""
    if not codes:
        return {}
    out_map: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_audit_single_short_chips_finmind, c, ohlcv_map.get(c)): c for c in codes}
        for fut in as_completed(futs):
            try:
                res = fut.result()
                out_map[res["Code"]] = res
            except Exception:
                continue
    return out_map


def _roc_to_iso_date(raw: str) -> str:
    """將民國 6～7 碼日期（如 '1151223'）轉為 'YYYY-MM-DD'"""
    s = re.sub(r"\D", "", str(raw or "").strip())
    if len(s) not in (6, 7):
        return ""
    try:
        return datetime.date(int(s[:-4]) + 1911, int(s[-4:-2]), int(s[-2:])).strftime("%Y-%m-%d")
    except Exception:
        return ""


def fetch_twse_latest_daily_quotes() -> tuple[pd.DataFrame, str, str]:
    """取得最新當日上市（TWSE）全市場收盤行情（優先即時盤後 MI_INDEX，自動與 OpenAPI 比對日期取最新）。

    背景：openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL 常延遲至傍晚才換日，
    而 www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX 於交易日 14:30 後即提供當日完整 OHLCV。
    """
    rwd_df = pd.DataFrame()
    rwd_date = ""
    try:
        j = fetch_json("https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?type=ALLBUT0999&response=json", retries=2, delay=2)
        if isinstance(j, dict) and j.get("stat") == "OK":
            raw_dt = str(j.get("date", "")).strip()
            if len(raw_dt) == 8 and raw_dt.isdigit():
                rwd_date = f"{raw_dt[:4]}-{raw_dt[4:6]}-{raw_dt[6:8]}"
            target_tbl = None
            for tbl in j.get("tables", []):
                title = str(tbl.get("title", ""))
                fields = tbl.get("fields", [])
                if "每日收盤行情" in title and "證券代號" in fields and "收盤價" in fields:
                    target_tbl = tbl
                    break
            if target_tbl and target_tbl.get("data"):
                raw_df = pd.DataFrame(target_tbl["data"], columns=target_tbl["fields"])
                sign_s = raw_df["漲跌(+/-)"].astype(str) if "漲跌(+/-)" in raw_df.columns else pd.Series("", index=raw_df.index)
                diff_s = to_num(raw_df["漲跌價差"]) if "漲跌價差" in raw_df.columns else pd.Series(np.nan, index=raw_df.index)
                signed_chg = np.where(sign_s.str.contains("-"), -diff_s.abs(), np.where(sign_s.str.contains(r"\+"), diff_s.abs(), diff_s))
                rwd_df = pd.DataFrame(
                    {
                        "Code": raw_df["證券代號"].astype(str).str.strip(),
                        "Name": raw_df["證券名稱"].astype(str).str.strip(),
                        "Open": to_num(raw_df["開盤價"]) if "開盤價" in raw_df.columns else np.nan,
                        "High": to_num(raw_df["最高價"]) if "最高價" in raw_df.columns else np.nan,
                        "Low": to_num(raw_df["最低價"]) if "最低價" in raw_df.columns else np.nan,
                        "Close": to_num(raw_df["收盤價"]),
                        "TradeVolume": to_num(raw_df["成交股數"]),
                        "TradeValue": to_num(raw_df["成交金額"]),
                        "Change": pd.Series(signed_chg, index=raw_df.index, dtype=float),
                        "QuoteDate": rwd_date,
                    }
                ).drop_duplicates(subset=["Code"])
                rwd_df = rwd_df[rwd_df["Close"].notna() & (rwd_df["Close"] > 0)].copy()
    except Exception as e:
        print(f"提示：TWSE RWD MI_INDEX 讀取失敗，將改用 OpenAPI 備援 -> {e}")

    # 若 RWD MI_INDEX 已成功取得當日完整行情且日期 >= 今日或正常非空，仍檢查是否需 OpenAPI 備援
    today_tw_iso = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)).strftime("%Y-%m-%d")
    if not rwd_df.empty and rwd_date >= today_tw_iso:
        return rwd_df, rwd_date, "TWSE_MI_INDEX"

    # 若還沒到今日（例如週末、盤前或 MI_INDEX 暫時維護），一併比對 OpenAPI 日期取較新者
    oa_df = pd.DataFrame()
    oa_date = ""
    try:
        rows_oa = fetch_json("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", retries=2, delay=2)
        if isinstance(rows_oa, list) and rows_oa:
            oa_date = _roc_to_iso_date(rows_oa[0].get("Date", ""))
            df_oa = pd.DataFrame(rows_oa)
            tv_col = find_col_optional(df_oa, ["TradeValue"])
            chg_col = find_col_optional(df_oa, ["Change"])
            op_col = find_col_optional(df_oa, ["OpeningPrice"])
            hi_col = find_col_optional(df_oa, ["HighestPrice"])
            lo_col = find_col_optional(df_oa, ["LowestPrice"])
            oa_df = pd.DataFrame(
                {
                    "Code": df_oa["Code"].astype(str).str.strip(),
                    "Name": df_oa["Name"].astype(str).str.strip(),
                    "Open": to_num(df_oa[op_col]) if op_col else np.nan,
                    "High": to_num(df_oa[hi_col]) if hi_col else np.nan,
                    "Low": to_num(df_oa[lo_col]) if lo_col else np.nan,
                    "Close": to_num(df_oa["ClosingPrice"]),
                    "TradeVolume": to_num(df_oa["TradeVolume"]),
                    "TradeValue": to_num(df_oa[tv_col]) if tv_col else np.nan,
                    "Change": to_num(df_oa[chg_col]) if chg_col else np.nan,
                    "QuoteDate": oa_date,
                }
            ).drop_duplicates(subset=["Code"])
            oa_df = oa_df[oa_df["Close"].notna() & (oa_df["Close"] > 0)].copy()
    except Exception as e:
        print(f"警告：TWSE OpenAPI STOCK_DAY_ALL 讀取失敗 -> {e}")

    if not rwd_df.empty and (oa_df.empty or rwd_date >= oa_date):
        return rwd_df, rwd_date, "TWSE_MI_INDEX"
    if not oa_df.empty:
        return oa_df, oa_date, "TWSE_OPENAPI"
    raise RuntimeError("無法從 TWSE MI_INDEX 或 OpenAPI 取得上市收盤行情。")


# ==========================================
# 5. 讀取上市（TWSE）與上櫃（TPEx）全市場資料
# ==========================================
def load_market_data() -> dict:
    """整合上市與上櫃全市場價量、真總市值、估值、營收、近 5 日投信籌碼與官方警示"""
    print("1/5 正在讀取上市（TWSE）全市場即時收盤行情（MI_INDEX 優先）、真總市值、估值、營收與近 5 日投信資料...")
    twse_base = "https://openapi.twse.com.tw/v1"

    twse_q, twse_quote_date, twse_quote_src = fetch_twse_latest_daily_quotes()
    df_twse_v = pd.DataFrame(fetch_json(f"{twse_base}/exchangeReport/BWIBBU_ALL"))
    df_twse_r = pd.DataFrame(fetch_json(f"{twse_base}/opendata/t187ap05_L"))

    twse_p = twse_q.copy()
    twse_p["Market"] = "上市"
    twse_p["Suffix"] = ".TW"
    twse_p = twse_p[twse_p["Code"].str.fullmatch(r"\d{4}", na=False)]
    twse_p["TradeValue"] = twse_p["TradeValue"].fillna(twse_p["Close"] * twse_p["TradeVolume"])

    twse_v = pd.DataFrame(
        {
            "Code": df_twse_v["Code"].astype(str).str.strip(),
            "PEratio": to_num(df_twse_v["PEratio"]),
            "DividendYield": to_num(df_twse_v["DividendYield"]),
        }
    ).drop_duplicates(subset=["Code"])

    cum_col_l = find_col_optional(df_twse_r, ["累計營業收入-前期比較增減(%)"])
    twse_r = pd.DataFrame(
        {
            "Code": df_twse_r[find_col(df_twse_r, ["公司代號", "SecuritiesCompanyCode"])].astype(str).str.strip(),
            "RevYoY": to_num(df_twse_r[find_col(df_twse_r, ["營業收入-去年同月增減(%)"])]),
            "CumYoY": to_num(df_twse_r[cum_col_l]) if cum_col_l else np.nan,
        }
    ).drop_duplicates(subset=["Code"])

    twse_all = twse_p.merge(twse_v, on="Code", how="inner").merge(twse_r, on="Code", how="inner")

    twse_chip, valid_chip_dates = fetch_twse_multiday_chips(TRUST_LOOKBACK_DAYS)
    twse_all = twse_all.merge(twse_chip, on="Code", how="left")

    print("2/5 正在讀取上櫃（TPEx）全市場股價、估值、營收、近 5 日投信與官方注意／處置公告...")
    tpex_base = "https://www.tpex.org.tw/openapi/v1"
    tpex_all = pd.DataFrame()
    tpex_status = "正常"

    try:
        df_tpex_p = pd.DataFrame(fetch_json(f"{tpex_base}/tpex_mainboard_daily_close_quotes"))
        df_tpex_v = pd.DataFrame(fetch_json(f"{tpex_base}/tpex_mainboard_peratio_analysis"))
        df_tpex_r = pd.DataFrame(fetch_json(f"{tpex_base}/mopsfin_t187ap05_O"))

        tp_val_col = find_col_optional(df_tpex_p, ["TransactionAmount", "TradeValue"])
        tp_chg_col = find_col_optional(df_tpex_p, ["Change"])
        tp_op_col = find_col_optional(df_tpex_p, ["Open", "OpeningPrice"])
        tp_hi_col = find_col_optional(df_tpex_p, ["High", "HighestPrice"])
        tp_lo_col = find_col_optional(df_tpex_p, ["Low", "LowestPrice"])
        tp_dt_col = find_col_optional(df_tpex_p, ["Date"])
        tpex_quote_date = _roc_to_iso_date(df_tpex_p[tp_dt_col].iloc[0]) if (tp_dt_col and not df_tpex_p.empty) else ""

        tpex_p = pd.DataFrame(
            {
                "Code": df_tpex_p[find_col(df_tpex_p, ["SecuritiesCompanyCode", "Code"])].astype(str).str.strip(),
                "Name": df_tpex_p[find_col(df_tpex_p, ["CompanyName", "Name"])].astype(str).str.strip(),
                "Open": to_num(df_tpex_p[tp_op_col]) if tp_op_col else np.nan,
                "High": to_num(df_tpex_p[tp_hi_col]) if tp_hi_col else np.nan,
                "Low": to_num(df_tpex_p[tp_lo_col]) if tp_lo_col else np.nan,
                "Close": to_num(df_tpex_p[find_col(df_tpex_p, ["Close", "ClosingPrice"])]),
                "TradeVolume": to_num(df_tpex_p[find_col(df_tpex_p, ["TradingShares", "TradeVolume"])]),
                "TradeValue": to_num(df_tpex_p[tp_val_col]) if tp_val_col else np.nan,
                "Change": to_num(df_tpex_p[tp_chg_col]) if tp_chg_col else np.nan,
                "QuoteDate": tpex_quote_date,
                "Market": "上櫃",
                "Suffix": ".TWO",
            }
        ).drop_duplicates(subset=["Code"])

        tpex_p = tpex_p[tpex_p["Code"].str.fullmatch(r"\d{4}", na=False)]
        tpex_p["TradeValue"] = tpex_p["TradeValue"].fillna(tpex_p["Close"] * tpex_p["TradeVolume"])

        tpex_v = pd.DataFrame(
            {
                "Code": df_tpex_v[find_col(df_tpex_v, ["SecuritiesCompanyCode", "Code"])].astype(str).str.strip(),
                "PEratio": to_num(df_tpex_v[find_col(df_tpex_v, ["PriceEarningRatio", "PEratio"])]),
                "DividendYield": to_num(df_tpex_v[find_col(df_tpex_v, ["YieldRatio", "DividendYield"])]),
            }
        ).drop_duplicates(subset=["Code"])

        cum_col_o = find_col_optional(df_tpex_r, ["累計營業收入-前期比較增減(%)"])
        tpex_r = pd.DataFrame(
            {
                "Code": df_tpex_r[find_col(df_tpex_r, ["公司代號", "SecuritiesCompanyCode"])].astype(str).str.strip(),
                "RevYoY": to_num(df_tpex_r[find_col(df_tpex_r, ["營業收入-去年同月增減(%)"])]),
                "CumYoY": to_num(df_tpex_r[cum_col_o]) if cum_col_o else np.nan,
            }
        ).drop_duplicates(subset=["Code"])

        tpex_all = tpex_p.merge(tpex_v, on="Code", how="inner").merge(tpex_r, on="Code", how="inner")

        tpex_chip = fetch_tpex_multiday_chips(valid_chip_dates, tpex_base)
        tpex_all = tpex_all.merge(tpex_chip, on="Code", how="left")
    except Exception as e:
        tpex_status = f"暫時無法連線（已略過上櫃，僅篩選上市）: {e}"
        print(f"警告：{tpex_status}")

    all_stocks = pd.concat([twse_all, tpex_all], ignore_index=True)

    # 併入真總市值（億元）
    shares_df = fetch_issued_shares_table()
    all_stocks = all_stocks.merge(shares_df, on="Code", how="left")
    all_stocks["MarketCapBillion"] = (all_stocks["Close"] * all_stocks["SharesIssued"]) / 1e8

    # 併入官方注意／處置股名單
    notice_codes, punish_codes = fetch_exchange_alerts()
    all_stocks["IsNotice"] = all_stocks["Code"].isin(notice_codes)
    all_stocks["IsPunish"] = all_stocks["Code"].isin(punish_codes)

    for col in ["TrustNet", "TrustNet5D", "ForeignNet", "ForeignNet5D", "DividendYield"]:
        if col not in all_stocks.columns:
            all_stocks[col] = 0.0
        all_stocks[col] = all_stocks[col].fillna(0.0)
    all_stocks["TrustBuyDays5D"] = all_stocks["TrustBuyDays5D"].fillna(0).astype(int)
    all_stocks["CumYoY"] = all_stocks["CumYoY"].fillna(all_stocks["RevYoY"])
    all_stocks["RevSustained"] = 0.60 * all_stocks["RevYoY"] + 0.40 * all_stocks["CumYoY"]

    valid_chg = all_stocks["Change"].dropna()
    adv_count = int((valid_chg > 0).sum())
    dec_count = int((valid_chg < 0).sum())
    adv_ratio = adv_count / (adv_count + dec_count) if (adv_count + dec_count) > 0 else 0.50

    latest_twse_date = (
        f"{valid_chip_dates[0][:4]}-{valid_chip_dates[0][4:6]}-{valid_chip_dates[0][6:8]}"
        if valid_chip_dates
        else "未知"
    )
    chip_days_count = len(valid_chip_dates) if valid_chip_dates else 1

    return {
        "all_stocks": all_stocks,
        "twse_raw_quotes": twse_q,
        "tpex_status": tpex_status,
        "adv_count": adv_count,
        "dec_count": dec_count,
        "adv_ratio": adv_ratio,
        "latest_twse_date": latest_twse_date,
        "chip_days_count": chip_days_count,
        "notice_count": len(notice_codes),
        "punish_count": len(punish_codes),
    }


# ==========================================
# 6. 0050 大盤擇時主開關 ＋ 輔助總經儀表板
# ==========================================
def evaluate_market_regime(market_info: dict) -> dict:
    """嚴格依 0050.TW 還原價（自動以 FinMind 補齊最新日）判定主控倉位，並彙整總經參考卡"""
    print("3/5 正在計算 0050 季線/半年線/月線主控開關（含 FinMind 最新日補齊）與國際總經參考指標...")
    df0050 = fetch_ohlcv_retry("0050.TW", period="1y")
    df0050, source_0050 = sync_0050_with_finmind(df0050)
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

    # v4.4：以近 1 年 0050 序列按週頻巡檢點遞迴推導 ±1.5% 遲滯緩衝帶狀態（可重入且完全對齊 10 年回測狀態機）
    ma20_s = c0050.rolling(20).mean()
    ma60_s = c0050.rolling(60).mean()
    ma120_s = c0050.rolling(120).mean()
    dates_0 = c0050.index

    def _step_hyst_scale(px_v: float, m20_v: float, m60_v: float, m120_v: float, prev_s: float | None) -> float:
        if SWITCH_HYST_PCT <= 0.0 or prev_s is None:
            if px_v >= m60_v:
                return 1.0
            if (px_v >= m120_v) or (px_v >= m20_v):
                return 0.5
            return 0.0
        up, dn = 1.0 + SWITCH_HYST_PCT, 1.0 - SWITCH_HYST_PCT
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
            running_scale = _step_hyst_scale(
                float(c0050.iloc[i]),
                float(ma20_s.iloc[i]),
                float(ma60_s.iloc[i]),
                float(ma120_s.iloc[i]),
                running_scale,
            )
    pos_scale = float(running_scale if running_scale is not None else 0.0)
    hyst_tag = f"（含 ±{SWITCH_HYST_PCT * 100:.1f}% 防洗盤遲滯帶）" if SWITCH_HYST_PCT > 0 else ""

    if pos_scale == 1.00:
        target_sat_n = TOP_N
        switch_title = "🟢 滿倉多頭模式（總倉位 100%）"
        switch_color = "#dc2626"
        switch_reason = f"0050 收盤 {p0:.2f} 穩守季線 {ma60_0:.2f} 多頭區{hyst_tag}（乖離 {bias60_0:+.1f}%），雙引擎全速運作。"
        switch_action = f"核心 0050 配置 50%（50,000 元）＋ 衛星龍頭最多 Top {TOP_N} 配置 50%（每檔 12,500 元）。"
    elif pos_scale == 0.50:
        target_sat_n = max(1, TOP_N // 2)
        switch_title = "🟡 半倉警戒模式（總倉位 50%）"
        switch_color = "#d97706"
        if p0 >= ma120_0 * (1.0 - SWITCH_HYST_PCT):
            switch_reason = f"0050 收盤 {p0:.2f} 低於季線升倉門檻，但仍守穩半年線 {ma120_0:.2f} 防守區{hyst_tag}。"
        else:
            switch_reason = f"0050 收盤 {p0:.2f} 處於月線 {ma20_0:.2f} 反彈觀察區{hyst_tag}。"
        switch_action = f"核心 0050 降至 25%（25,000 元）＋ 衛星縮減為最多 Top {target_sat_n}（每檔 12,500 元），保留 50% 現金。"
    else:
        target_sat_n = 0
        switch_title = "🔴 空手避險模式（總倉位 0%，附觀察名單）"
        switch_color = "#16a34a"
        reentry_20 = ma20_0 * (1.0 + SWITCH_HYST_PCT)
        switch_reason = f"0050 收盤 {p0:.2f} 低於半年線 {ma120_0:.2f} 與月線有效站回門檻 {reentry_20:.2f}{hyst_tag}，維持長空頭防禦機制。"
        switch_action = f"資金紀律維持 0% 投入（保留 100,000 元現金）；下方另列目前最強勢龍頭 Top {TOP_N} 作為觀察名單（建議股數為 0）。"

    ref_notes = []

    twse_date = market_info.get("latest_twse_date", "未知")
    if twse_date != "未知":
        lag_days = abs((pd.to_datetime(twse_date) - yf_latest_dt).days)
        if lag_days > 2:
            ref_notes.append(
                f"⚠️ 資料日期提醒：TWSE 籌碼日（{twse_date}）與 0050 報價日（{yf_latest_date}）相差 {lag_days} 天，請確認報價是否尚未更新。"
            )

    adv_count = market_info["adv_count"]
    dec_count = market_info["dec_count"]
    adv_ratio = market_info["adv_ratio"]

    if adv_ratio >= 0.55:
        br_title, br_color = "🟢 全面偏多", "#dc2626"
    elif adv_ratio >= 0.45:
        br_title, br_color = "🟡 族群輪動", "#d97706"
    else:
        br_title, br_color = "🔴 結構偏弱", "#16a34a"
    br_detail = f"上漲 {adv_count} / 下跌 {dec_count}（{adv_ratio * 100:.1f}%）"
    if p0 >= ma20_0 and adv_ratio < 0.40:
        ref_notes.append("⚠️ 市場寬度提醒：0050 站上月線但全市場逾六成個股收黑，呈現「拉積盤」結構，衛星個股切勿過度追價。")

    macro_map = fetch_ohlcv_batch(["TWD=X", "^SOX", "TSM", "^VIX", "^TNX"], period="6mo", max_workers=5)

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
    us_parts, us_pts = [], 0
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
    r_parts = []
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


# ==========================================
# 7. 衛星部位：三階段漏斗（真市值龍頭池 ＋ 技術與處置濾網 ＋ FinMind 財報/融資體檢）
# ==========================================
def fetch_upcoming_exdiv_30d(days_ahead: int = 30) -> dict[str, str]:
    """抓取 TWSE（TWT48U_ALL）與 TPEx（tpex_exright_prepost）未來 30 天內除權息預告"""
    now_tw = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
    start_str = now_tw.date().strftime("%Y-%m-%d")
    end_str = (now_tw.date() + datetime.timedelta(days=days_ahead)).strftime("%Y-%m-%d")
    exdiv_map: dict[str, str] = {}

    try:
        rows_l = fetch_json("https://openapi.twse.com.tw/v1/exchangeReport/TWT48U_ALL", retries=2, delay=2)
        for r in rows_l:
            code = str(r.get("Code", "")).strip()
            ex_dt = _roc_to_iso_date(r.get("Date", ""))
            if not (code and ex_dt and start_str <= ex_dt <= end_str):
                continue
            kind = str(r.get("Exdividend", "除權息")).strip() or "除權息"
            if kind in ("息", "權", "權息"):
                kind = f"除{kind}"
            cash = pd.to_numeric(str(r.get("CashDividend", "")).replace(",", ""), errors="coerce")
            cash_txt = f"({float(cash):.2f}元)" if (pd.notna(cash) and float(cash) > 0) else ""
            exdiv_map[code] = f"📅 {ex_dt} {kind}{cash_txt}"
    except Exception:
        pass

    try:
        rows_o = fetch_json("https://www.tpex.org.tw/openapi/v1/tpex_exright_prepost", retries=2, delay=2)
        for r in rows_o:
            code = str(r.get("SecuritiesCompanyCode", "")).strip()
            ex_dt = _roc_to_iso_date(r.get("ExRrightsExDividendDate", ""))
            if not (code and ex_dt and start_str <= ex_dt <= end_str):
                continue
            kind = str(r.get("ExRrightsExDividend", "除權息")).strip() or "除權息"
            cash = pd.to_numeric(str(r.get("CashDividend", "")).replace(",", ""), errors="coerce")
            cash_txt = f"({float(cash):.2f}元)" if (pd.notna(cash) and float(cash) > 0) else ""
            exdiv_map[code] = f"📅 {ex_dt} {kind}{cash_txt}"
    except Exception:
        pass

    return exdiv_map


def load_long_term_holdings(holdings_file: str = LONG_TERM_HOLDINGS_FILE) -> pd.DataFrame:
    """讀取真實長線持股紀錄檔 long_term_holdings.csv"""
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
    except Exception as e:
        print(f"警告：讀取 {holdings_file} 失敗 -> {e}")
        return pd.DataFrame(columns=cols)


def load_previous_satellite_holdings(history_dir: str = HISTORY_DIR, real_holdings: pd.DataFrame | None = None) -> tuple[set[str], str | None]:
    """優先使用 long_term_holdings.csv 真實衛星庫存（排除 ETF）；若為空則退回 history/ 最新非今日快照（供 v4.3 Top 8 緩衝）"""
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
    now_tw = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")

    candidates = []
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
    except Exception:
        return set(), None


def select_satellite_stocks(
    all_stocks: pd.DataFrame,
    regime: dict,
    chip_days_count: int,
    prev_sat_codes: set[str] | None = None,
) -> tuple[pd.DataFrame, str]:
    """執行三階段龍頭動能篩選，並於空手模式下自動轉為觀察名單"""
    pos_scale = regime["pos_scale"]
    target_sat_n = regime["target_sat_n"]
    watch_only = pos_scale == 0.0
    watch_target_n = TOP_N if watch_only else target_sat_n

    if watch_only:
        print("4/5 大盤主開關為「0% 空手避險」，改以「觀察名單模式」挑選目前最強勢真龍頭 Top 4（不計入實際投入金額）...")

    # 第一階段：優先以「真總市值」取前 180 大；若股本表異常才退回當日成交金額排序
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
    print(f"4/5 {pool_label}初篩出 {len(shortlist)} 檔，正在精算 20日均量、60/120日動能與處置股過濾...")

    if shortlist.empty:
        return pd.DataFrame(), f"第一階段（{pool_label}）無符合條件之標的，本期衛星部位維持現金觀望。"

    ticker_map = {row["Code"]: f"{row['Code']}{row['Suffix']}" for _, row in shortlist.iterrows()}
    ohlcv_map = fetch_ohlcv_batch(list(ticker_map.values()), period="1y", max_workers=YF_MAX_WORKERS)

    records = []
    returns_map = {}

    for _, row in shortlist.iterrows():
        code = row["Code"]
        ticker = ticker_map[code]
        ohlcv = ohlcv_map.get(ticker)
        if ohlcv is None or ohlcv.empty or len(ohlcv) < 125:
            continue

        try:
            c = ohlcv["Close"]
            v = ohlcv["Volume"]
            last_c = float(c.iloc[-1])
            ma5 = float(c.tail(5).mean())
            ma10 = float(c.tail(10).mean())
            ma20 = float(c.tail(20).mean())
            ma60 = float(c.tail(60).mean())
            atr14 = compute_atr14(ohlcv)

            vol_med = float(v.tail(20).median())
            if vol_med > 0:
                avg_val_20 = float((c * v).tail(20).mean())
            else:
                avg_val_20 = float(row["TradeValue"])

            # v4.5：Skip-5 動能（剔除近 5 個交易日短線反轉噪音，10 年 PIT 實證顯著提升 Sharpe 與 2022 防禦力）
            if SKIP_RECENT_DAYS > 0 and len(c) >= 121 + SKIP_RECENT_DAYS:
                base_skip = float(c.iloc[-1 - SKIP_RECENT_DAYS])
                mom60 = base_skip / float(c.iloc[-61 - SKIP_RECENT_DAYS]) - 1.0
                mom120 = base_skip / float(c.iloc[-121 - SKIP_RECENT_DAYS]) - 1.0
            else:
                mom60 = last_c / float(c.iloc[-61]) - 1.0
                mom120 = last_c / float(c.iloc[-121]) - 1.0
            comp_mom = 0.50 * mom60 + 0.50 * mom120
            trend_r2_60 = compute_trend_r2_60(c)
            bias20 = last_c / ma20 - 1.0
            bias60 = last_c / ma60 - 1.0
            ret60 = c.pct_change().dropna().tail(60)

            returns_map[code] = ret60
            records.append(
                {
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
            )
        except Exception:
            continue

    if not records:
        return pd.DataFrame(), "無法取得衛星候選股歷史報價，本期衛星部位暫保留為現金。"

    tech_df = pd.DataFrame(records)
    merged = shortlist.merge(tech_df, on="Code", how="inner")

    # 第二階段濾網：20 日均量 >= 1 億、站上月季線、60 日乖離 <= 35%、剔除官方處置股
    before_punish = merged[
        (merged["AvgVal20"] >= MIN_AVG_VAL_20)
        & (merged["AboveMA60"])
        & (merged["AboveMA20"])
        & (merged["Bias60"] <= MAX_BIAS_60)
    ].copy()

    excluded_punish = int(before_punish["IsPunish"].sum())
    strict_pool = before_punish[~before_punish["IsPunish"]].copy()

    if strict_pool.empty:
        return pd.DataFrame(), "本期無任何非處置龍頭股同時通過「20日均量>=1億、站上月季線、60日乖離<=35%」濾網，維持現金觀望。"

    denom_val = strict_pool["AvgVal20"] * max(1, chip_days_count) + 1.0
    strict_pool["TrustValRatio5D"] = (strict_pool["TrustNet5D"] * strict_pool["Close"]) / denom_val

    # v4.3：動能因子結合 75% 純複合動能 + 25% 60日對數趨勢平滑度 R²（優先挑選穩健推升龍頭）
    strict_pool["r_mom_raw"] = strict_pool["CompMom"].rank(pct=True)
    strict_pool["r_r2"] = strict_pool["TrendR2_60"].rank(pct=True)
    strict_pool["r_mom"] = (1.0 - TREND_R2_SUBWEIGHT) * strict_pool["r_mom_raw"] + TREND_R2_SUBWEIGHT * strict_pool["r_r2"]
    strict_pool["r_rev"] = strict_pool["RevSustained"].rank(pct=True)
    strict_pool["r_trust"] = strict_pool["TrustValRatio5D"].rank(pct=True)
    strict_pool["FinalScore"] = (
        WEIGHTS["mom"] * strict_pool["r_mom"]
        + WEIGHTS["rev"] * strict_pool["r_rev"]
        + WEIGHTS["trust"] * strict_pool["r_trust"]
    )
    ranked = strict_pool.sort_values("FinalScore", ascending=False).reset_index(drop=True)

    # 第三階段：對前段高分候選股（最多前 20 名）執行 FinMind 季報品質、現金流與融資過熱體檢
    audit_codes = ranked["Code"].head(FINMIND_AUDIT_TOP_N).tolist()
    print(f"4/5 正在透過 FinMind 對前 {len(audit_codes)} 檔高分候選龍頭執行季報獲利、現金流與融資過熱體檢...")
    fm_df = audit_candidates_with_finmind(audit_codes)
    ranked = ranked.merge(fm_df, on="Code", how="left")

    # 先套用 FinMind 獲利品質與融資過熱濾網，建立「最終合格排序池」
    qualified_indices = []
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
            if pd.notna(mg_chg) and float(mg_chg) > MAX_MARGIN_CHG_10D:
                skipped_margin += 1
                continue
            if pd.notna(mg_use) and pd.notna(mg_chg) and float(mg_use) > MAX_MARGIN_USAGE_PCT and float(mg_chg) > 0.0:
                skipped_margin += 1
                continue

        qualified_indices.append(idx)

    qualified = ranked.loc[qualified_indices].copy().reset_index(drop=True)
    if qualified.empty:
        return pd.DataFrame(), "通過技術濾網之龍頭股未通過 FinMind 獲利品質與融資過熱體檢，本期維持現金觀望。"

    prev_held = set(prev_sat_codes or set())

    def is_too_correlated(cand_code: str, chosen_list: list[int]) -> bool:
        cand_ret = returns_map.get(cand_code)
        if cand_ret is None:
            return False
        for s_i in chosen_list:
            sel_ret = returns_map.get(qualified.loc[s_i, "Code"])
            if sel_ret is not None:
                aligned = pd.concat([cand_ret, sel_ret], axis=1).dropna()
                if len(aligned) >= 20:
                    cv = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                    if not np.isnan(cv) and cv > MAX_PAIR_CORR:
                        return True
        return False

    selected_idx: list[int] = []
    hold_status_map: dict[int, str] = {}
    skipped_corr = 0
    kept_by_buffer = 0

    # v4.2 換股緩衝（Rank Buffer）：非空手期時，舊持股若仍在合格池前 8 名內則優先續抱省稅費
    if not watch_only and prev_held:
        buffer_slice = qualified.head(RANK_BUFFER_HOLD_N)
        for idx, r in buffer_slice.iterrows():
            if len(selected_idx) >= watch_target_n:
                break
            if r["Code"] in prev_held:
                if not is_too_correlated(r["Code"], selected_idx):
                    selected_idx.append(idx)
                    hold_status_map[idx] = f"續抱(前{RANK_BUFFER_HOLD_N}緩衝)"
                    kept_by_buffer += 1
                else:
                    skipped_corr += 1

    # 依評分由高至低補齊剩餘名額
    for idx, r in qualified.iterrows():
        if len(selected_idx) >= watch_target_n:
            break
        if idx in selected_idx:
            continue
        if not is_too_correlated(r["Code"], selected_idx):
            selected_idx.append(idx)
            hold_status_map[idx] = "觀察追蹤" if watch_only else ("續抱" if r["Code"] in prev_held else "新進")
        else:
            skipped_corr += 1

    sat_picks = qualified.loc[selected_idx].copy()
    sat_picks["HoldStatus"] = [hold_status_map[i] for i in selected_idx]
    sat_picks = sat_picks.reset_index(drop=True)

    buffer_msg = f"、前 {RANK_BUFFER_HOLD_N} 緩衝續抱 {kept_by_buffer} 檔" if kept_by_buffer > 0 else ""
    filter_stats = (
        f"自{pool_label}精篩 {len(strict_pool)} 檔（剔除處置 {excluded_punish} 檔）"
        f"，經 FinMind 體檢（淘汰本業虧損 {skipped_quality} 檔、極端融資 {skipped_margin} 檔）"
        f"與相關性去重（上限 {MAX_PAIR_CORR:.2f}，跳過 {skipped_corr} 檔{buffer_msg}）"
    )
    if watch_only:
        note = (
            f"【空手避險｜僅供觀察】{filter_stats}後選出目前最強真龍頭 Top {len(sat_picks)}；"
            f"紀律維持 0% 空手留現金，待 0050 有效站回月線或半年線（+{SWITCH_HYST_PCT * 100:.1f}% 遲滯門檻）後再進場。"
        )
    else:
        note = f"{filter_stats}後入選 {len(sat_picks)} / {target_sat_n} 檔（寧缺勿濫，缺額自動保留為現金）。"
    return sat_picks, note


# ==========================================
# 8. 組裝完整投資組合配置表、長線再平衡行動清單與 HTML 週報
# ==========================================
def build_rebalance_action_plan(
    real_holdings: pd.DataFrame,
    display_df: pd.DataFrame,
    market_info: dict,
    regime: dict,
    exdiv_map: dict[str, str] | None = None,
) -> dict:
    """比對真實長線持股（long_term_holdings.csv）與本期目標配置，產出明確的買賣股數與 20% 災難底線檢核"""
    exdiv_map = exdiv_map or {}
    if real_holdings is None or real_holdings.empty:
        return {"has_holdings": False, "rows": [], "total_cost": 0, "total_value": 0, "total_pnl": 0, "total_ret_pct": 0.0}

    # 建立目標部位對照表（空手觀察名單目標股數為 0）
    target_map: dict[str, dict] = {}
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

    # 建立全市場最新收盤對照表（含 TWSE MI_INDEX 全部 ETF 與上市櫃個股）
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
    if not all_df.empty:
        for _, r in all_df.iterrows():
            c = str(r.get("Code", "")).strip()
            p = float(pd.to_numeric(r.get("Close", np.nan), errors="coerce"))
            if c and np.isfinite(p) and p > 0:
                px_lookup[c] = (p, str(r.get("Market", "")), str(r.get("Name", c)))

    buy_fee = 0.001425
    sell_fee = 0.001425
    pos_scale = float(regime["pos_scale"])

    action_rows: list[dict] = []
    seen_codes: set[str] = set()
    total_cost = 0.0
    total_net_val = 0.0

    # 1. 先檢核目前實際持有的每一檔長線部位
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
        else:
            sfx = ".TWO" if mkt == "上櫃" else ".TW"
            df_fb = fetch_ohlcv_retry(f"{code}{sfx}", period="1mo")
            curr_px = float(df_fb["Close"].iloc[-1]) if (df_fb is not None and not df_fb.empty) else np.nan

        is_etf = (code == "0050") or (mkt == "ETF")
        tax_rate = 0.001 if is_etf else 0.003

        if np.isfinite(curr_px) and curr_px > 0 and cost_px > 0:
            cost_amt = shares * cost_px * (1.0 + buy_fee)
            net_val = shares * curr_px * (1.0 - sell_fee - tax_rate)
            pnl = int(round(net_val - cost_amt))
            ret_pct = round((net_val / cost_amt - 1.0) * 100.0, 2)
            total_cost += cost_amt
            total_net_val += net_val
            disaster_sl = round(cost_px * (1.0 - DISASTER_SL_PCT), 2)
            hit_disaster = (not is_etf) and (curr_px <= disaster_sl)
        else:
            pnl = "—"
            ret_pct = "—"
            disaster_sl = "—"
            hit_disaster = False

        tgt = target_map.get(code)
        t_shares = tgt["target_shares"] if tgt else 0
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
        elif delta_twd < REBALANCE_MIN_DELTA_TWD:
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

    # 2. 列出本期新入選但尚未持有的目標部位
    for code, tgt in target_map.items():
        if code in seen_codes or tgt["target_shares"] <= 0:
            continue
        bp_hint = f"（建議買價 {tgt['buy_mid']}）" if tgt["buy_mid"] not in ("—", "", None) else ""
        action_rows.append(
            {
                "類型": "核心" if code == "0050" else "衛星",
                "代號": code,
                "名稱": tgt["name"],
                "現有股數": 0,
                "買進均價": "—",
                "最新收盤": round(tgt["price"], 2) if np.isfinite(tgt["price"]) else "—",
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


def build_portfolio_table(
    regime: dict,
    sat_picks: pd.DataFrame,
    exdiv_map: dict[str, str] | None = None,
    tdcc_map: dict[str, dict[str, float]] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """組裝完整零股配置清單（相容既有 CSV 欄位結構，並新增外資 5 日、融資過熱、30 日除權息預告與 TDCC 大戶持股）"""
    exdiv_map = exdiv_map or {}
    tdcc_map = tdcc_map or {}
    pos_scale = regime["pos_scale"]
    watch_only = pos_scale == 0.0
    p0 = regime["p0"]
    ma60_0 = regime["ma60_0"]

    core_budget = int(round(TOTAL_BUDGET * CORE_RATIO * pos_scale))
    sat_unit_budget = int(round((TOTAL_BUDGET * SAT_RATIO) / TOP_N))

    portfolio_rows = []

    if core_budget > 0:
        core_shares = int(core_budget // p0)
        core_est = int(round(core_shares * p0))
        bz0 = regime["buy_zone_0050"]
        ex_0050 = exdiv_map.get("0050", "")
        portfolio_rows.append(
            {
                "部位角色": f"核心 0050 ({int(CORE_RATIO * pos_scale * 100)}%)",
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
                "60日漲幅(%)": round(regime["mom60_0050"], 1),
                "120日漲幅(%)": round(regime["mom120_0050"], 1),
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
                role_label = f"衛星龍頭 ({round(sat_unit_budget / TOTAL_BUDGET * 100, 1)}%)"
                target_b = sat_unit_budget
                shares = int(sat_unit_budget // px)
                est = int(round(shares * px))

            mcap = round(float(r["MarketCapBillion"]), 1) if pd.notna(r.get("MarketCapBillion")) else "—"
            opm = round(float(r["OpMarginPct"]), 1) if pd.notna(r.get("OpMarginPct")) else "—"
            cfo = round(float(r["CFO_TTM_B"]), 1) if pd.notna(r.get("CFO_TTM_B")) else "—"
            mg_chg = round(float(r["MarginChg10DPct"]), 1) if pd.notna(r.get("MarginChg10DPct")) else "—"

            flags = []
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
            big400 = td_info.get("big400_pct", "—")
            big1000 = td_info.get("big1000_pct", "—")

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
                    "20%災難底線": round(px * (1.0 - DISASTER_SL_PCT), 2),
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

    total_invested = sum(item["預估投入(元)"] for item in portfolio_rows)
    cash_reserve = max(0, TOTAL_BUDGET - total_invested)
    actual_invest_pct = round(total_invested / TOTAL_BUDGET * 100.0, 1)

    portfolio_rows.append(
        {
            "部位角色": f"現金保留 ({round(cash_reserve / TOTAL_BUDGET * 100, 1)}%)",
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


def render_html_report(
    display_df: pd.DataFrame,
    regime: dict,
    market_info: dict,
    sat_filter_note: str,
    stats: dict,
    ai_brief_html: str | None = None,
    rebalance_plan: dict | None = None,
) -> str:
    """產生 HTML 雙引擎專業週報 v4.4（去過度擬合實證版：0050 ±1.5% 遲滯擇時 ＋ 60% 動能R² / 40% 持續營收 ＋ 前 10 名緩衝）"""
    now_tw = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
    run_date = now_tw.strftime("%Y-%m-%d %H:%M (台北時間)")

    if 14 <= now_tw.day <= 20:
        week_badge_bg = "#fef3c7"
        week_badge_border = "#f59e0b"
        week_badge_fg = "#92400e"
        week_badge_text = f"🔄【本月換股週｜月營收已全數公告】請依下方清單執行月頻再平衡；舊持股仍在合格前 {RANK_BUFFER_HOLD_N} 名優先續抱、差額 &lt; {REBALANCE_MIN_DELTA_TWD:,} 元免動省摩擦。"
    else:
        week_badge_bg = "#e0f2fe"
        week_badge_border = "#0284c7"
        week_badge_fg = "#075985"
        week_badge_text = f"🛡️【每週例行巡檢週】本月原則續抱原持股降摩擦；僅在上方「0050 主開關跨過 ±{SWITCH_HYST_PCT * 100:.1f}% 遲滯帶變檔」或「個股收盤跌破 20% 災難底線」時調整。"

    ref_notes_html = "".join(
        f'<li style="margin: 4px 0; color: #334155;">{msg}</li>' for msg in regime["ref_notes"]
    )

    rows_html = ""
    for idx, row in display_df.iterrows():
        role = str(row["部位角色"])
        if role.startswith("核心"):
            bg_color = "#eff6ff"
            role_bg, role_fg = "#1d4ed8", "#ffffff"
        elif role.startswith("觀察"):
            bg_color = "#fffbeb"
            role_bg, role_fg = "#b45309", "#ffffff"
        elif role.startswith("現金"):
            bg_color = "#f8fafc"
            role_bg, role_fg = "#64748b", "#ffffff"
        else:
            bg_color = "#ffffff" if idx % 2 == 0 else "#fcfcfd"
            role_bg, role_fg = "#0f766e", "#ffffff"

        mcap_sub = f"市值{row['總市值(億)']:,.0f}億" if isinstance(row["總市值(億)"], (int, float)) else str(row["市場"])
        flag_str = str(row.get("風險標記", "正常"))
        flag_badge = (
            f'<br><span style="font-size: 10px; color: #b91c1c; font-weight: 700;">{flag_str}</span>'
            if flag_str not in ("正常", "—", "")
            else ""
        )

        px_str = f"{row['收盤價']:.2f}" if row["代號"] != "TWD" else "—"
        if isinstance(row["建議買進價"], (int, float)):
            is_etf_row = row["市場"] == "ETF"
            bp_str = format_tw_price(float(row["建議買進價"]), is_etf=is_etf_row)
            bz_str = str(row["建議買進區間"])
            buy_cell_html = f"{bp_str}<br><span style=\"font-size: 10px; color: #64748b; font-weight: 400;\">{bz_str}</span>"
        else:
            buy_cell_html = "—"

        if isinstance(row["建議賣出價"], (int, float)):
            sp_str = format_tw_price(float(row["建議賣出價"]), is_etf=False)
            sz_str = str(row["建議賣出區間"])
            sell_cell_html = f"{sp_str}<br><span style=\"font-size: 10px; color: #64748b; font-weight: 400;\">{sz_str}</span>"
        elif row["建議賣出價"] not in ("—", "", None):
            sell_cell_html = f"{row['建議賣出價']}<br><span style=\"font-size: 10px; color: #64748b; font-weight: 400;\">{row['建議賣出區間']}</span>"
        else:
            sell_cell_html = "—"

        ma60_str = f"{row['季線(60MA)']:.2f}" if isinstance(row["季線(60MA)"], (int, float)) else str(row["季線(60MA)"])
        sl_str = f"{row['20%災難底線']:.2f}" if isinstance(row["20%災難底線"], (int, float)) else str(row["20%災難底線"])

        yoy_str = f"{row['營收YoY(%)']:+.1f}%" if isinstance(row["營收YoY(%)"], (int, float)) else "—"
        cum_str = f"累計{row['累計YoY(%)']:+.1f}%" if isinstance(row["累計YoY(%)"], (int, float)) else ""
        m60_str = f"{row['60日漲幅(%)']:+.1f}%" if isinstance(row["60日漲幅(%)"], (int, float)) else "—"
        m120_str = f"半年{row['120日漲幅(%)']:+.1f}%" if isinstance(row["120日漲幅(%)"], (int, float)) else ""

        if isinstance(row["投信5日買超(張)"], (int, float)):
            t5 = int(row["投信5日買超(張)"])
            f5 = int(row["外資5日買超(張)"]) if isinstance(row.get("外資5日買超(張)"), (int, float)) else 0
            tdays = int(row["投信5日買超天數"]) if isinstance(row["投信5日買超天數"], (int, float)) else 0
            b400 = row.get("400張大戶(%)", "—")
            b400_part = f"<br><span style=\"font-size: 10px; color: #0f766e; font-weight: 600;\">400張大戶 {b400:.1f}%</span>" if isinstance(b400, (int, float)) else ""
            trust_str = f"投信{t5:+,}<br><span style=\"font-size: 10px; color: #64748b; font-weight: 400;\">外資{f5:+,}｜買{tdays}天</span>{b400_part}"
        else:
            trust_str = "—"

        if isinstance(row["營益率(%)"], (int, float)):
            opm_str = f"營益{row['營益率(%)']:.1f}%"
            cfo_part = f"CFO{row['近4季現金流(億)']:+.1f}億" if isinstance(row["近4季現金流(億)"], (int, float)) else ""
            mg_part = f"融資{row['10日融資(%)']:+.1f}%" if isinstance(row["10日融資(%)"], (int, float)) else ""
            sub_q = "｜".join([p for p in [cfo_part, mg_part] if p])
            quality_html = f"{opm_str}<br><span style=\"font-size: 10px; color: #64748b; font-weight: 400;\">{sub_q}</span>"
        else:
            quality_html = "—"

        score_str = f"{row['綜合評分']:.3f}" if isinstance(row["綜合評分"], (int, float)) else str(row["綜合評分"])
        shares_str = (
            f"{int(row['建議零股股數']):,} 股"
            if (row["代號"] != "TWD" and not role.startswith("觀察"))
            else ("0 (觀察)" if role.startswith("觀察") else "—")
        )

        name_wrap = "white-space: nowrap;" if row["代號"] != "TWD" else "white-space: normal;"
        disp_name = "避險現金" if row["代號"] == "TWD" else row["名稱"]
        rows_html += f"""
      <tr style="background-color: {bg_color}; border-bottom: 1px solid #e2e8f0;">
        <td style="padding: 8px 4px; text-align: left; vertical-align: top;">
          <span style="display: inline-block; padding: 2px 5px; border-radius: 4px; background-color: {role_bg}; color: {role_fg}; font-size: 9.5px; font-weight: 700;">{role}</span><br>
          <span style="font-weight: 700; color: #0f172a; font-size: 11.5px; {name_wrap}">{row['代號']} {disp_name}</span>
          <span style="font-size: 9.5px; color: #64748b; white-space: nowrap;">({row['市場']})</span>{flag_badge}
        </td>
        <td style="padding: 8px 4px; text-align: right; vertical-align: top; font-size: 10.5px; color: #0f172a;">
          <strong style="font-size: 11.5px;">{px_str}</strong> <span style="font-size: 9.5px; color: #64748b;">(季{ma60_str})</span><br>
          <span style="color: #b45309; font-weight: 700;">買 {buy_cell_html}</span><br>
          <span style="color: #be123c; font-weight: 700; font-size: 9.5px;">賣 {sell_cell_html}</span>
        </td>
        <td style="padding: 8px 4px; text-align: right; vertical-align: top; font-size: 10px; color: #334155;">
          <span style="color: #dc2626; font-weight: 600;">營{yoy_str}</span> <span style="color: #64748b;">({cum_str})</span><br>
          <span style="color: #0369a1; font-weight: 600;">60日{m60_str}｜{m120_str}</span><br>
          {trust_str}
        </td>
        <td style="padding: 8px 4px; text-align: right; vertical-align: top; font-size: 10.5px; color: #0f172a;">
          <span style="color: #2563eb; font-weight: 700;">{score_str}</span><br>
          <strong>{shares_str}</strong><br>
          <span style="font-size: 9.5px; color: #475569;">{int(row['預估投入(元)']):,}元</span>
        </td>
      </tr>
    """

    cards = regime["macro_cards"]
    rebal_section = ""
    if rebalance_plan and rebalance_plan.get("has_holdings"):
        rb_rows_html = ""
        for rr in rebalance_plan["rows"]:
            pnl_v = rr["淨損益(元)"]
            ret_v = rr["報酬率(%)"]
            if isinstance(pnl_v, (int, float)) and isinstance(ret_v, (int, float)):
                p_col = "#dc2626" if pnl_v > 0 else ("#16a34a" if pnl_v < 0 else "#475569")
                pnl_cell = f"<span style='color:{p_col};font-weight:700;'>{pnl_v:+,} 元<br><span style='font-size:10px;'>{ret_v:+.2f}%</span></span>"
            else:
                pnl_cell = "—"
            rb_rows_html += f"""
            <tr style="background-color:{rr['_bg']}; border-bottom:1px solid #e2e8f0;">
              <td style="padding:8px 6px; vertical-align:top;">
                <span style="font-size:10px; color:#64748b; font-weight:700;">{rr['類型']}</span><br>
                <strong style="color:#0f172a;">{rr['代號']} {rr['名稱']}</strong>
              </td>
              <td style="padding:8px 6px; text-align:right; vertical-align:top;">
                現有 <strong>{rr['現有股數']:,}</strong> 股<br>
                <span style="font-size:10px; color:#64748b;">目標 {rr['目標股數']:,} 股</span>
              </td>
              <td style="padding:8px 6px; text-align:right; vertical-align:top;">
                均 {rr['買進均價']}<br>
                <strong style="color:#0f172a;">現 {rr['最新收盤']}</strong>
              </td>
              <td style="padding:8px 6px; text-align:right; vertical-align:top;">{pnl_cell}</td>
              <td style="padding:8px 6px; vertical-align:top; font-size:11px; font-weight:700; color:{rr['_color']}; line-height:1.45;">{rr['建議操作']}</td>
            </tr>
            """
        tot_p = rebalance_plan["total_pnl"]
        tot_r = rebalance_plan["total_ret_pct"]
        tot_col = "#dc2626" if tot_p > 0 else ("#16a34a" if tot_p < 0 else "#334155")
        rebal_section = f"""
    <!-- 我的長線持股再平衡操作清單 -->
    <div style="padding: 18px 20px; background-color: #f8fafc; border-top: 1px solid #e2e8f0;">
      <div style="font-size: 13.5px; font-weight: 700; color: #0f172a; margin-bottom: 8px; line-height:1.5;">
        📋 長線持股現況<br>
        <span style="font-size:11.5px; color:#475569; font-weight:400;">投入 {rebalance_plan['total_cost']:,} 元 → 淨值 {rebalance_plan['total_value']:,} 元｜淨損益 <span style="color:{tot_col}; font-weight:700;">{tot_p:+,} 元 ({tot_r:+.2f}%)</span></span>
      </div>
      <table style="width: 100%; border-collapse: collapse; font-size: 11.5px; background: #ffffff;">
        <thead>
          <tr style="background-color: #e2e8f0; color: #1e293b;">
            <th style="padding: 8px 6px; text-align: left;">標的</th>
            <th style="padding: 8px 6px; text-align: right;">股數</th>
            <th style="padding: 8px 6px; text-align: right;">價位</th>
            <th style="padding: 8px 6px; text-align: right;">損益</th>
            <th style="padding: 8px 6px; text-align: left;">建議動作</th>
          </tr>
        </thead>
        <tbody>
          {rb_rows_html}
        </tbody>
      </table>
    </div>
"""
    else:
        rebal_section = f"""
    <div style="padding: 12px 26px; background-color: #f8fafc; border-top: 1px solid #e2e8f0; font-size: 12px; color: #475569;">
      📋 <strong>長線持股再平衡模組已就緒：</strong>目前 <code>{LONG_TERM_HOLDINGS_FILE}</code> 尚無持股紀錄；日後買進 0050 或衛星龍頭後填入該檔，每週報將自動計算淨損益、20% 災難底線與精準加減碼股數。
    </div>
"""

    ai_section = ""
    if ai_brief_html:
        ai_section = f"""
    <!-- AI_BRIEF_START -->
    <div style="padding: 18px 26px; background-color: #fefce8; border-top: 1px solid #fde68a;">
      <div style="font-size: 14px; font-weight: 700; color: #854d0e; margin-bottom: 8px;">
        🤖 Antigravity AI 質化研究與風險雷達（輔助參考，嚴守上方量化紀律）
      </div>
      <div style="font-size: 13px; color: #334155; line-height: 1.7; background: #ffffff; border: 1px solid #fde68a; border-radius: 6px; padding: 14px 16px;">
        {ai_brief_html}
      </div>
    </div>
    <!-- AI_BRIEF_END -->
"""

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8">
</head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Noto Sans TC', sans-serif; background-color: #f1f5f9; padding: 12px; margin: 0;">
  <div style="max-width: 680px; margin: 0 auto; background-color: #ffffff; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);">

    <!-- 頂部標題 -->
    <div style="background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%); color: #ffffff; padding: 20px 22px;">
      <h2 style="margin: 0 0 6px 0; font-size: 19.5px;">📊 台股雙引擎量化週報 v4.4｜50% 0050 遲滯擇時 ＋ 50% 動能營收龍頭 Top {TOP_N}</h2>
      <p style="margin: 0; font-size: 12px; color: #cbd5e1; line-height: 1.5;">
        產生時間：{run_date} &nbsp;|&nbsp; 總預算：{TOTAL_BUDGET:,} 元 &nbsp;|&nbsp; 市值 Top {LEADER_POOL_SIZE} × 動能60%(含R²)／營收40% × 前{RANK_BUFFER_HOLD_N}名緩衝
      </p>
    </div>

    <!-- 換股週 vs 巡檢週 提示條 -->
    <div style="padding: 12px 26px; background-color: {week_badge_bg}; border-bottom: 2px solid {week_badge_border}; color: {week_badge_fg}; font-size: 13px; font-weight: 700;">
      {week_badge_text}
    </div>

    <!-- 0050 主控開關區塊 -->
    <div style="padding: 18px 26px; background-color: #f8fafc; border-bottom: 1px solid #e2e8f0;">
      <div style="padding: 14px 18px; background-color: #ffffff; border: 1px solid #e2e8f0; border-left: 6px solid {regime['switch_color']}; border-radius: 6px;">
        <div style="font-size: 17px; font-weight: 700; color: {regime['switch_color']}; margin-bottom: 6px;">
          {regime['switch_title']}
        </div>
        <div style="font-size: 13px; color: #334155; line-height: 1.6;">
          <strong>判定依據：</strong>{regime['switch_reason']}<br>
          <strong>操作指令：</strong>{regime['switch_action']}<br>
          <strong>0050 均線位階：</strong>現價 <strong>{regime['p0']:.2f}</strong> ｜ 月線(20MA) {regime['ma20_0']:.2f} ｜ 季線(60MA) {regime['ma60_0']:.2f} ｜ 半年線(120MA) {regime['ma120_0']:.2f}<br>
          <strong>本期實際試算：</strong>建議投入 <strong>{stats['total_invested']:,} 元（{stats['actual_invest_pct']}%）</strong> ｜ 保留現金 <strong>{stats['cash_reserve']:,} 元</strong>
        </div>
      </div>
    </div>

    <!-- 投資組合配置主表格 -->
    <div style="padding: 16px 14px;">
      <div style="font-size: 13.5px; font-weight: 700; color: #0f172a; margin-bottom: 10px;">
        📌 本期目標配置、觀察名單
      </div>
      <table style="width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 11px; line-height: 1.4;">
        <thead>
          <tr style="background-color: #e2e8f0; color: #1e293b;">
            <th style="width: 28%; padding: 7px 4px; text-align: left;">角色／標的</th>
            <th style="width: 26%; padding: 7px 4px; text-align: right;">收盤／買賣</th>
            <th style="width: 28%; padding: 7px 4px; text-align: right;">營收／動能／籌碼</th>
            <th style="width: 18%; padding: 7px 4px; text-align: right;">評分／股數</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
      <div style="margin-top: 10px; font-size: 12px; color: #475569;">
        • 衛星選股狀態：{sat_filter_note}
      </div>
    </div>
{rebal_section}{ai_section}
    <!-- 輔助總經儀表板（僅供參考，不干擾 0050 主開關） -->
    <div style="padding: 16px 26px 20px 26px; background-color: #f8fafc; border-top: 1px solid #e2e8f0;">
      <div style="font-size: 13px; font-weight: 700; color: #334155; margin-bottom: 10px;">
        🧭 輔助總經與市場情緒儀表板（僅供人工參考，不干擾上方 0050 主控開關）
      </div>
      <table style="width: 100%; border-collapse: separate; border-spacing: 6px 6px; margin: 0 -6px; table-layout: fixed;">
        <tr>
          <td style="width: 50%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['breadth']['color']}; border-radius: 6px; padding: 9px; vertical-align: top;">
            <div style="font-size: 10.5px; color: #64748b;">台股內部寬度</div>
            <div style="font-size: 12px; font-weight: 700; color: {cards['breadth']['color']}; margin: 3px 0;">{cards['breadth']['title']}</div>
            <div style="font-size: 10.5px; color: #475569;">{cards['breadth']['detail']}</div>
          </td>
          <td style="width: 50%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['fx']['color']}; border-radius: 6px; padding: 9px; vertical-align: top;">
            <div style="font-size: 10.5px; color: #64748b;">外資熱錢 (台幣)</div>
            <div style="font-size: 12px; font-weight: 700; color: {cards['fx']['color']}; margin: 3px 0;">{cards['fx']['title']}</div>
            <div style="font-size: 10.5px; color: #475569;">{cards['fx']['detail']}</div>
          </td>
        </tr>
        <tr>
          <td style="width: 50%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['us_tech']['color']}; border-radius: 6px; padding: 9px; vertical-align: top;">
            <div style="font-size: 10.5px; color: #64748b;">美股科技 (費半/TSM)</div>
            <div style="font-size: 12px; font-weight: 700; color: {cards['us_tech']['color']}; margin: 3px 0;">{cards['us_tech']['title']}</div>
            <div style="font-size: 10.5px; color: #475569;">{cards['us_tech']['detail']}</div>
          </td>
          <td style="width: 50%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['risk']['color']}; border-radius: 6px; padding: 9px; vertical-align: top;">
            <div style="font-size: 10.5px; color: #64748b;">風險情緒 (VIX/美債)</div>
            <div style="font-size: 12px; font-weight: 700; color: {cards['risk']['color']}; margin: 3px 0;">{cards['risk']['title']}</div>
            <div style="font-size: 10.5px; color: #475569;">{cards['risk']['detail']}</div>
          </td>
        </tr>
      </table>

      <div style="margin-top: 12px; padding: 10px 14px; background-color: #ffffff; border: 1px dashed #cbd5e1; border-radius: 6px; font-size: 12px;">
        <ul style="margin: 2px 0 2px 18px; padding: 0;">
          {ref_notes_html}
        </ul>
      </div>
    </div>

    <!-- 實戰操作鐵律與資料同步狀態頁尾 -->
    <div style="padding: 14px 20px; background-color: #f1f5f9; border-top: 1px solid #e2e8f0; font-size: 11.5px; color: #475569; line-height: 1.6;">
      <strong>v4.4 去過度擬合執行紀律（10 年三大空頭動態入池＋樣本外驗證）：</strong><br>
      1. <strong>遲滯擇時與雙因子評分：</strong>0050 主開關設 ±{SWITCH_HYST_PCT * 100:.1f}% 遲滯帶防盤整洗盤；衛星採 <strong>60% 品質動能（含 25% R² 趨勢平滑度）＋ 40% 持續月營收</strong> 排序（法人籌碼僅供檢視不線性追高），舊持股居前 {RANK_BUFFER_HOLD_N} 名續抱、僅設 20% 災難底線隔日出場。<br>
      2. <strong>買賣區間與品質防雷：</strong>自動剔除處置股、本業虧損（EPS／營益率 ≤ 0）與極端融資失控股；買進價依月線乖離與 ATR 換算，賣出區間對應季線過熱乖離（+35%～+50%）供分批減碼參考。<br>
      3. <strong>資料狀態：</strong>TWSE 籌碼 {market_info['latest_twse_date']}（{market_info['chip_days_count']}日累計）｜0050 報價 {regime['yf_latest_date']}（{regime['source_0050']}）｜上櫃：{market_info['tpex_status']}
    </div>
  </div>
</body>
</html>
"""


def run_picker(output_dir: str = ".", ai_brief_html: str | None = None) -> dict:
    """執行完整 v4.2b 雙引擎選股流程，匯出 CSV、HTML 週報與結構化 JSON 摘要"""
    load_dotenv_file()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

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

    html_content = render_html_report(
        display_df=display_df,
        regime=regime,
        market_info=market_info,
        sat_filter_note=sat_filter_note,
        stats=stats,
        ai_brief_html=ai_brief_html,
        rebalance_plan=rebalance_plan,
    )
    html_path.write_text(html_content, encoding="utf-8")

    now_tw = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
    summary_payload = {
        "version": "4.4",
        "generated_at_tw": now_tw.strftime("%Y-%m-%d %H:%M:%S"),
        "is_rebalance_week": 14 <= now_tw.day <= 20,
        "prev_snapshot_date": prev_snap_dt,
        "prev_satellite_holdings": sorted(prev_sat_codes),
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
