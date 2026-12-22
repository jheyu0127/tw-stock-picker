import datetime
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# 1. 架構 1 核心參數設定（50% 0050 擇時 + 50% 龍頭動能 Top 4）
# ==========================================
TOTAL_BUDGET = 100000            # 總預算（新台幣 10 萬元）
CORE_RATIO = 0.50                # 核心部位：0050 擇時（50%）
SAT_RATIO = 0.50                 # 衛星部位：龍頭動能（50%）
TOP_N = 4                        # 滿倉期衛星最多持股檔數（半倉期自動縮為 Top 2）

LEADER_POOL_SIZE = 150           # 免費版龍頭池：全市場當日成交金額前 150 大
SHORTLIST_N = 90                 # 送入 yfinance 驗證 20 日均量與 60/120 日動能之上限
MIN_DAY_VAL_PRE = 50_000_000     # 初篩單日最低成交金額：5,000 萬元
MIN_AVG_VAL_20 = 100_000_000     # 精篩近 20 日平均成交金額：1 億元（剔除一日行情冷門股）
MAX_PE = 80.0                    # 容許高成長龍頭股之本益比上限
MAX_BIAS_60 = 0.35               # 避開末升段過熱：60 日乖離率上限 35%
MAX_PAIR_CORR = 0.75             # 族群分散：60 日日報酬相關係數上限
DISASTER_SL_PCT = 0.20           # 極端黑天鵝災難底線參考（非盤中緊停損）
TRUST_LOOKBACK_DAYS = 5          # v4.1：投信籌碼改採近 5 個交易日累計，降低單日雜訊
YF_MAX_WORKERS = 6               # v4.1：Yahoo 報價併發抓取執行緒數（避開 curl_cffi 逾時）

# 高訊噪比三因子權重（總和 1.0，對齊 5 年驗證架構）
WEIGHTS = {
    "mom": 0.45,                 # 純價格複合動能（60日 50% + 120日 50%）
    "rev": 0.35,                 # 持續營收成長（當月 YoY 60% + 累計 YoY 40%）
    "trust": 0.20,               # v4.1：近 5 日投信累計買賣超金額佔 5 日均成交額比例
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

_YF_SESSION = requests.Session()
_YF_SESSION.headers.update(HEADERS)


# ==========================================
# 2. 通用工具函式（含連線重試、批次 yfinance 與防呆）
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
            df = pd.DataFrame(
                {
                    "Open": pd.to_numeric(q.get("open"), errors="coerce"),
                    "High": pd.to_numeric(q.get("high"), errors="coerce"),
                    "Low": pd.to_numeric(q.get("low"), errors="coerce"),
                    "Close": pd.to_numeric(close_vals, errors="coerce"),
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
    for attempt in range(1, max(2, retries)):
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


def get_close_series(ticker: str, period: str = "1y") -> pd.Series:
    """取得單一標的還原收盤價序列"""
    df = fetch_ohlcv_retry(ticker, period=period)
    return df["Close"] if not df.empty else pd.Series(dtype=float)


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


def calc_suggested_buy_zone(
    close: float,
    ma5: float,
    ma10: float,
    ma20: float,
    ma60: float,
    atr14: float,
    is_etf: bool = False,
) -> dict:
    """依月線乖離分級 × 均線支撐 × ATR14 波動校正，計算合理分批買進區間與參考買價。

    設計原則（對齊動能策略，避免過深踏空也避免高乖離追高）：
    - 核心 ETF（0050）：以現價至回測 0.8 倍 ATR14 作為換股週分批承接帶。
    - 衛星個股依月線乖離率 Bias20 分三級：
      1) Bias20 <= 8%（溫和起漲）：貼近月線～5日線，取 [max(MA20, Close-2*ATR), min(Close, max(MA5, Close-0.5*ATR))]
      2) 8% < Bias20 <= 18%（中度延伸）：等回測 10日線～5日線，取 [max(MA20, min(MA10, Close-1.5*ATR)), min(Close*0.98, max(MA5, Close-1.0*ATR))]
      3) Bias20 > 18%（高乖離過熱）：嚴禁追高，等回吐 1.2～2.0 倍 ATR 或回測 5日線，取 [max(MA20, min(MA5, Close-2.0*ATR)), min(Close*0.95, max(MA5, Close-1.2*ATR))]
    """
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

        # 保護下界與區間寬度合理性（確保 low < high <= close）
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


# ==========================================
# 3. 投信籌碼多日累計抓取（TWSE + TPEx 近 5 日）
# ==========================================
def fetch_twse_multiday_chips(lookback_days: int = TRUST_LOOKBACK_DAYS) -> tuple[pd.DataFrame, list[str]]:
    """抓取上市（TWSE T86）近 N 個交易日之累計投信與外資買賣超股數，並回傳有效交易日列表（YYYYMMDD）"""
    empty_df = pd.DataFrame(columns=["Code", "TrustNet", "TrustNet5D", "TrustBuyDays5D", "ForeignNet"])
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

    # 往前最多回推 14 個日曆日，湊滿 lookback_days 個有效交易日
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
    )
    out = latest_df.merge(agg, on="Code", how="outer")
    out["TrustNet"] = out["TrustNet"].fillna(0.0)
    out["ForeignNet"] = out["ForeignNet"].fillna(0.0)
    out["TrustNet5D"] = out["TrustNet5D"].fillna(0.0)
    out["TrustBuyDays5D"] = out["TrustBuyDays5D"].fillna(0).astype(int)
    return out, valid_dates


def fetch_tpex_multiday_chips(valid_dates_ymd: list[str], tpex_base: str) -> pd.DataFrame:
    """抓取上櫃（TPEx）近 N 個交易日累計投信與外資買賣超股數；失敗時降級為 OpenAPI 單日"""
    empty_df = pd.DataFrame(columns=["Code", "TrustNet", "TrustNet5D", "TrustBuyDays5D", "ForeignNet"])
    daily_frames: list[pd.DataFrame] = []

    for ymd in valid_dates_ymd:
        date_slash = f"{ymd[:4]}/{ymd[4:6]}/{ymd[6:8]}"
        url = f"https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade?type=Daily&sect=EW&date={date_slash}&response=json"
        try:
            raw = fetch_json(url, retries=2, delay=2)
            tables = raw.get("tables") if isinstance(raw, dict) else None
            if tables and tables[0].get("data"):
                rows = tables[0]["data"]
                # TPEx dailyTrade 欄位：索引 0=代號、4=外資(不含外資自營商)買賣超股數、13=投信買賣超股數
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
        )
        out = latest_df.merge(agg, on="Code", how="outer")
        out["TrustNet"] = out["TrustNet"].fillna(0.0)
        out["ForeignNet"] = out["ForeignNet"].fillna(0.0)
        out["TrustNet5D"] = out["TrustNet5D"].fillna(0.0)
        out["TrustBuyDays5D"] = out["TrustBuyDays5D"].fillna(0).astype(int)
        return out

    # 降級容錯：改抓 TPEx OpenAPI 最新單日（修正含連字號與空白之實際欄位名稱）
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
            fb["TrustBuyDays5D"] = (fb["TrustNet"] > 0).astype(int)
            return fb
    except Exception as ce:
        print(f"警告：上櫃三大法人資料取得失敗（略過）-> {ce}")

    return empty_df


# ==========================================
# 4. 讀取上市（TWSE）與上櫃（TPEx）全市場資料
# ==========================================
def load_market_data() -> dict:
    """整合上市與上櫃全市場價量、估值、營收與近 5 日投信籌碼"""
    print("1/5 正在讀取上市（TWSE）全市場股價、估值、營收與近 5 日投信資料...")
    twse_base = "https://openapi.twse.com.tw/v1"

    df_twse_p = pd.DataFrame(fetch_json(f"{twse_base}/exchangeReport/STOCK_DAY_ALL"))
    df_twse_v = pd.DataFrame(fetch_json(f"{twse_base}/exchangeReport/BWIBBU_ALL"))
    df_twse_r = pd.DataFrame(fetch_json(f"{twse_base}/opendata/t187ap05_L"))

    tv_col = find_col_optional(df_twse_p, ["TradeValue"])
    chg_col = find_col_optional(df_twse_p, ["Change"])

    twse_p = pd.DataFrame(
        {
            "Code": df_twse_p["Code"].astype(str).str.strip(),
            "Name": df_twse_p["Name"].astype(str).str.strip(),
            "Close": to_num(df_twse_p["ClosingPrice"]),
            "TradeVolume": to_num(df_twse_p["TradeVolume"]),
            "TradeValue": to_num(df_twse_p[tv_col]) if tv_col else np.nan,
            "Change": to_num(df_twse_p[chg_col]) if chg_col else np.nan,
            "Market": "上市",
            "Suffix": ".TW",
        }
    ).drop_duplicates(subset=["Code"])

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

    # 上市近 5 日三大法人籌碼
    twse_chip, valid_chip_dates = fetch_twse_multiday_chips(TRUST_LOOKBACK_DAYS)
    twse_all = twse_all.merge(twse_chip, on="Code", how="left")

    # 讀取上櫃（TPEx）資料（含容錯降級）
    print("2/5 正在讀取上櫃（TPEx）全市場股價、估值、營收與近 5 日投信資料...")
    tpex_base = "https://www.tpex.org.tw/openapi/v1"
    tpex_all = pd.DataFrame()
    tpex_status = "正常"

    try:
        df_tpex_p = pd.DataFrame(fetch_json(f"{tpex_base}/tpex_mainboard_daily_close_quotes"))
        df_tpex_v = pd.DataFrame(fetch_json(f"{tpex_base}/tpex_mainboard_peratio_analysis"))
        df_tpex_r = pd.DataFrame(fetch_json(f"{tpex_base}/mopsfin_t187ap05_O"))

        tp_val_col = find_col_optional(df_tpex_p, ["TransactionAmount", "TradeValue"])
        tp_chg_col = find_col_optional(df_tpex_p, ["Change"])

        tpex_p = pd.DataFrame(
            {
                "Code": df_tpex_p[find_col(df_tpex_p, ["SecuritiesCompanyCode", "Code"])].astype(str).str.strip(),
                "Name": df_tpex_p[find_col(df_tpex_p, ["CompanyName", "Name"])].astype(str).str.strip(),
                "Close": to_num(df_tpex_p[find_col(df_tpex_p, ["Close", "ClosingPrice"])]),
                "TradeVolume": to_num(df_tpex_p[find_col(df_tpex_p, ["TradingShares", "TradeVolume"])]),
                "TradeValue": to_num(df_tpex_p[tp_val_col]) if tp_val_col else np.nan,
                "Change": to_num(df_tpex_p[tp_chg_col]) if tp_chg_col else np.nan,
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
    for col in ["TrustNet", "TrustNet5D", "ForeignNet", "DividendYield"]:
        all_stocks[col] = all_stocks[col].fillna(0.0)
    all_stocks["TrustBuyDays5D"] = all_stocks["TrustBuyDays5D"].fillna(0).astype(int)
    all_stocks["CumYoY"] = all_stocks["CumYoY"].fillna(all_stocks["RevYoY"])
    all_stocks["RevSustained"] = 0.60 * all_stocks["RevYoY"] + 0.40 * all_stocks["CumYoY"]

    # 計算全市場內部寬度（騰落比，供總經儀表板參考）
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
        "tpex_status": tpex_status,
        "adv_count": adv_count,
        "dec_count": dec_count,
        "adv_ratio": adv_ratio,
        "latest_twse_date": latest_twse_date,
        "chip_days_count": chip_days_count,
    }


# ==========================================
# 5. 0050 大盤擇時主開關 ＋ 輔助總經儀表板
# ==========================================
def evaluate_market_regime(market_info: dict) -> dict:
    """嚴格依 0050.TW 還原價 60MA/120MA/20MA 判定主控倉位，並彙整總經參考卡"""
    print("3/5 正在計算 0050 季線/半年線/月線主控開關與國際總經參考指標...")
    df0050 = fetch_ohlcv_retry("0050.TW", period="1y")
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

    if p0 >= ma60_0:
        pos_scale = 1.00
        target_sat_n = TOP_N
        switch_title = "🟢 滿倉多頭模式（總倉位 100%）"
        switch_color = "#dc2626"
        switch_reason = f"0050 收盤 {p0:.2f} 站上季線 {ma60_0:.2f}（乖離 {bias60_0:+.1f}%），雙引擎全速運作。"
        switch_action = f"核心 0050 配置 50%（50,000 元）＋ 衛星龍頭最多 Top {TOP_N} 配置 50%（每檔 12,500 元）。"
    elif (p0 >= ma120_0) or (p0 >= ma20_0):
        pos_scale = 0.50
        target_sat_n = max(1, TOP_N // 2)
        switch_title = "🟡 半倉警戒模式（總倉位 50%）"
        switch_color = "#d97706"
        if p0 >= ma120_0:
            switch_reason = f"0050 收盤 {p0:.2f} 跌破季線 {ma60_0:.2f}，但仍守穩半年線 {ma120_0:.2f}。"
        else:
            switch_reason = f"0050 雖在半年線 {ma120_0:.2f} 之下，但已率先站回月線 {ma20_0:.2f} 呈現反彈訊號。"
        switch_action = f"核心 0050 降至 25%（25,000 元）＋ 衛星縮減為最多 Top {target_sat_n}（每檔 12,500 元），保留 50% 現金。"
    else:
        pos_scale = 0.00
        target_sat_n = 0
        switch_title = "🔴 空手避險模式（總倉位 0%，附觀察名單）"
        switch_color = "#16a34a"
        switch_reason = f"0050 收盤 {p0:.2f} 同時跌破半年線 {ma120_0:.2f} 與月線 {ma20_0:.2f}，啟動長空頭防禦機制。"
        switch_action = f"資金紀律維持 0% 投入（保留 100,000 元現金）；下方另列目前最強勢龍頭 Top {TOP_N} 作為觀察名單（建議股數為 0）。"

    ref_notes = []

    # 資料日期同步防呆檢查
    twse_date = market_info.get("latest_twse_date", "未知")
    if twse_date != "未知":
        lag_days = abs((pd.to_datetime(twse_date) - yf_latest_dt).days)
        if lag_days > 2:
            ref_notes.append(
                f"⚠️ 資料日期提醒：TWSE 籌碼日（{twse_date}）與 Yahoo Finance 最新交易日（{yf_latest_date}）相差 {lag_days} 天，請確認報價是否尚未更新。"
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

    # 批次抓取國際總經參考指標（匯率、費半、台積電 ADR、VIX、10Y 美債）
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
        "ref_notes": ref_notes,
        "macro_cards": {
            "breadth": {"title": br_title, "detail": br_detail, "color": br_color},
            "fx": {"title": fx_title, "detail": fx_detail, "color": fx_color},
            "us_tech": {"title": us_title, "detail": us_detail, "color": us_color},
            "risk": {"title": risk_title, "detail": risk_detail, "color": risk_color},
        },
    }


# ==========================================
# 6. 衛星部位：龍頭動能選股（兩階段漏斗＋三因子評分＋去重）
# ==========================================
def select_satellite_stocks(all_stocks: pd.DataFrame, regime: dict, chip_days_count: int) -> tuple[pd.DataFrame, str]:
    """執行兩階段龍頭動能篩選，並於空手模式下自動轉為觀察名單"""
    pos_scale = regime["pos_scale"]
    target_sat_n = regime["target_sat_n"]
    watch_only = pos_scale == 0.0
    watch_target_n = TOP_N if watch_only else target_sat_n

    if watch_only:
        print("4/5 大盤主開關為「0% 空手避險」，改以「觀察名單模式」挑選目前最強勢龍頭 Top 4（不計入實際投入金額）...")

    leaders = all_stocks.sort_values("TradeValue", ascending=False).head(LEADER_POOL_SIZE).copy()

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
    print(f"4/5 龍頭池前 {LEADER_POOL_SIZE} 大初篩出 {len(shortlist)} 檔，正在透過 yfinance 批次精算 20日均量與 60/120日動能...")

    if shortlist.empty:
        return pd.DataFrame(), "第一階段龍頭初篩無符合條件之標的，本期衛星部位維持現金觀望。"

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

            mom60 = last_c / float(c.iloc[-61]) - 1.0
            mom120 = last_c / float(c.iloc[-121]) - 1.0
            comp_mom = 0.50 * mom60 + 0.50 * mom120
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

    strict_pool = merged[
        (merged["AvgVal20"] >= MIN_AVG_VAL_20)
        & (merged["AboveMA60"])
        & (merged["AboveMA20"])
        & (merged["Bias60"] <= MAX_BIAS_60)
    ].copy()

    if strict_pool.empty:
        return pd.DataFrame(), "本期無任何龍頭股同時通過「20日均量>=1億、站上月季線、60日乖離<=35%」嚴格濾網，維持現金觀望。"

    # v4.1：投信籌碼改採近 5 日累計買賣超金額佔 5 日均成交金額比例
    denom_val = strict_pool["AvgVal20"] * max(1, chip_days_count) + 1.0
    strict_pool["TrustValRatio5D"] = (strict_pool["TrustNet5D"] * strict_pool["Close"]) / denom_val

    strict_pool["r_mom"] = strict_pool["CompMom"].rank(pct=True)
    strict_pool["r_rev"] = strict_pool["RevSustained"].rank(pct=True)
    strict_pool["r_trust"] = strict_pool["TrustValRatio5D"].rank(pct=True)
    strict_pool["FinalScore"] = (
        WEIGHTS["mom"] * strict_pool["r_mom"]
        + WEIGHTS["rev"] * strict_pool["r_rev"]
        + WEIGHTS["trust"] * strict_pool["r_trust"]
    )
    ranked = strict_pool.sort_values("FinalScore", ascending=False).reset_index(drop=True)

    selected_idx = []
    skipped_corr = 0
    for idx, r in ranked.iterrows():
        if len(selected_idx) >= watch_target_n:
            break
        cand_ret = returns_map.get(r["Code"])
        too_corr = False
        if cand_ret is not None:
            for s_i in selected_idx:
                sel_ret = returns_map.get(ranked.loc[s_i, "Code"])
                if sel_ret is not None:
                    aligned = pd.concat([cand_ret, sel_ret], axis=1).dropna()
                    if len(aligned) >= 20:
                        cv = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                        if not np.isnan(cv) and cv > MAX_PAIR_CORR:
                            too_corr = True
                            break
        if not too_corr:
            selected_idx.append(idx)
        else:
            skipped_corr += 1

    sat_picks = ranked.loc[selected_idx].copy().reset_index(drop=True)
    if watch_only:
        note = (
            f"【空手避險｜僅供觀察追蹤】從 {len(strict_pool)} 檔抗跌多頭龍頭股中，經近 {chip_days_count} 日投信平滑與相關性去重"
            f"（上限 {MAX_PAIR_CORR:.2f}，跳過 {skipped_corr} 檔）選出目前最強 Top {len(sat_picks)}；"
            f"紀律上維持 0% 空手留現金，待 0050 站回月線或半年線後再考慮進場。"
        )
    else:
        note = (
            f"嚴格篩出 {len(strict_pool)} 檔多頭龍頭股，經近 {chip_days_count} 日投信平滑與相關性去重"
            f"（上限 {MAX_PAIR_CORR:.2f}，跳過 {skipped_corr} 檔同質標的）"
            f"後入選 {len(sat_picks)} / {target_sat_n} 檔（寧缺勿濫，缺額自動轉為現金）。"
        )
    return sat_picks, note


# ==========================================
# 7. 組裝完整投資組合配置表與產生 HTML 週報
# ==========================================
def build_portfolio_table(regime: dict, sat_picks: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """組裝完整零股配置清單（相容既有 CSV 欄位結構，並新增 5 日投信累計欄）"""
    pos_scale = regime["pos_scale"]
    watch_only = pos_scale == 0.0
    p0 = regime["p0"]
    ma60_0 = regime["ma60_0"]

    core_budget = int(round(TOTAL_BUDGET * CORE_RATIO * pos_scale))
    sat_unit_budget = int(round((TOTAL_BUDGET * SAT_RATIO) / TOP_N))  # 每檔固定 12,500 元

    portfolio_rows = []

    if core_budget > 0:
        core_shares = int(core_budget // p0)
        core_est = int(round(core_shares * p0))
        bz0 = regime["buy_zone_0050"]
        portfolio_rows.append(
            {
                "部位角色": f"核心 0050 ({int(CORE_RATIO * pos_scale * 100)}%)",
                "市場": "ETF",
                "代號": "0050",
                "名稱": "元大台灣50",
                "收盤價": round(p0, 2),
                "建議買進價": bz0["buy_mid"],
                "建議買進區間": bz0["zone_str"],
                "買價依據": bz0["basis"],
                "季線(60MA)": round(ma60_0, 2),
                "20%災難底線": "依大盤開關",
                "營收YoY(%)": "—",
                "累計YoY(%)": "—",
                "60日漲幅(%)": round(regime["mom60_0050"], 1),
                "120日漲幅(%)": round(regime["mom120_0050"], 1),
                "投信買超(張)": "—",
                "投信5日買超(張)": "—",
                "投信5日買超天數": "—",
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

            portfolio_rows.append(
                {
                    "部位角色": role_label,
                    "市場": r["Market"],
                    "代號": r["Code"],
                    "名稱": r["Name"],
                    "收盤價": round(px, 2),
                    "建議買進價": bz["buy_mid"],
                    "建議買進區間": bz["zone_str"],
                    "買價依據": bz["basis"],
                    "季線(60MA)": round(float(r["MA60"]), 2),
                    "20%災難底線": round(px * (1.0 - DISASTER_SL_PCT), 2),
                    "營收YoY(%)": round(float(r["RevYoY"]), 1),
                    "累計YoY(%)": round(float(r["CumYoY"]), 1),
                    "60日漲幅(%)": round(float(r["Mom60"]) * 100.0, 1),
                    "120日漲幅(%)": round(float(r["Mom120"]) * 100.0, 1),
                    "投信買超(張)": int(round(float(r["TrustNet"]) / 1000.0)),
                    "投信5日買超(張)": int(round(float(r["TrustNet5D"]) / 1000.0)),
                    "投信5日買超天數": int(r["TrustBuyDays5D"]),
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
            "收盤價": 1.00,
            "建議買進價": "—",
            "建議買進區間": "—",
            "買價依據": "—",
            "季線(60MA)": "—",
            "20%災難底線": "—",
            "營收YoY(%)": "—",
            "累計YoY(%)": "—",
            "60日漲幅(%)": "—",
            "120日漲幅(%)": "—",
            "投信買超(張)": "—",
            "投信5日買超(張)": "—",
            "投信5日買超天數": "—",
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
) -> str:
    """產生 HTML 雙引擎專業週報（支援自動嵌入 AI 質化分析區塊）"""
    now_tw = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
    run_date = now_tw.strftime("%Y-%m-%d %H:%M (台北時間)")

    if 14 <= now_tw.day <= 20:
        week_badge_bg = "#fef3c7"
        week_badge_border = "#f59e0b"
        week_badge_fg = "#92400e"
        week_badge_text = "🔄【本月換股週（月營收已全數公告）】請依下方清單執行「0050 核心＋衛星龍頭」月頻再平衡。"
    else:
        week_badge_bg = "#e0f2fe"
        week_badge_border = "#0284c7"
        week_badge_fg = "#075985"
        week_badge_text = "🛡️【每週例行巡檢週】本月原則續抱原持股（減少手續費與洗盤）；僅在上方「0050 主開關降倉／轉空手」或「舊持股收盤跌破 20% 災難底線」時調整部位。"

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

        px_str = f"{row['收盤價']:.2f}" if row["代號"] != "TWD" else "—"
        if isinstance(row["建議買進價"], (int, float)):
            is_etf_row = row["市場"] == "ETF"
            bp_str = format_tw_price(float(row["建議買進價"]), is_etf=is_etf_row)
            bz_str = str(row["建議買進區間"])
            buy_cell_html = f"{bp_str}<br><span style=\"font-size: 10px; color: #64748b; font-weight: 400;\">{bz_str}</span>"
        else:
            buy_cell_html = "—"
        ma60_str = f"{row['季線(60MA)']:.2f}" if isinstance(row["季線(60MA)"], (int, float)) else str(row["季線(60MA)"])
        sl_str = f"{row['20%災難底線']:.2f}" if isinstance(row["20%災難底線"], (int, float)) else str(row["20%災難底線"])

        yoy_str = f"{row['營收YoY(%)']:+.1f}%" if isinstance(row["營收YoY(%)"], (int, float)) else "—"
        cum_str = f"累計{row['累計YoY(%)']:+.1f}%" if isinstance(row["累計YoY(%)"], (int, float)) else ""
        m60_str = f"{row['60日漲幅(%)']:+.1f}%" if isinstance(row["60日漲幅(%)"], (int, float)) else "—"
        m120_str = f"半年{row['120日漲幅(%)']:+.1f}%" if isinstance(row["120日漲幅(%)"], (int, float)) else ""

        if isinstance(row["投信5日買超(張)"], (int, float)):
            t5 = int(row["投信5日買超(張)"])
            t1 = int(row["投信買超(張)"]) if isinstance(row["投信買超(張)"], (int, float)) else 0
            tdays = int(row["投信5日買超天數"]) if isinstance(row["投信5日買超天數"], (int, float)) else 0
            trust_str = f"{t5:+,} 張<br><span style=\"font-size: 11px; color: #64748b; font-weight: 400;\">單日{t1:+,}｜買{tdays}天</span>"
        else:
            trust_str = "—"

        score_str = f"{row['綜合評分']:.3f}" if isinstance(row["綜合評分"], (int, float)) else str(row["綜合評分"])
        shares_str = (
            f"{int(row['建議零股股數']):,} 股"
            if (row["代號"] != "TWD" and not role.startswith("觀察"))
            else ("0 (觀察)" if role.startswith("觀察") else "—")
        )

        rows_html += f"""
      <tr style="background-color: {bg_color}; border-bottom: 1px solid #e2e8f0;">
        <td style="padding: 11px 8px; text-align: center;">
          <span style="display: inline-block; padding: 3px 7px; border-radius: 4px; background-color: {role_bg}; color: {role_fg}; font-size: 11px; font-weight: 700;">{role}</span>
        </td>
        <td style="padding: 11px 6px; text-align: center; font-weight: 700; color: #0f172a;">
          {row['代號']}<br><span style="font-size: 10px; color: #64748b; font-weight: 400;">{row['市場']}</span>
        </td>
        <td style="padding: 11px 6px; text-align: left; font-weight: 700; color: #0f172a;">{row['名稱']}</td>
        <td style="padding: 11px 6px; text-align: right; font-weight: 600; color: #0f172a;">{px_str}</td>
        <td style="padding: 11px 6px; text-align: right; font-weight: 700; color: #b45309;">{buy_cell_html}</td>
        <td style="padding: 11px 6px; text-align: right; color: #475569;">{ma60_str}</td>
        <td style="padding: 11px 6px; text-align: right; color: #16a34a; font-weight: 600;">{sl_str}</td>
        <td style="padding: 11px 6px; text-align: right; color: #dc2626; font-weight: 600;">
          {yoy_str}<br><span style="font-size: 11px; color: #64748b; font-weight: 400;">{cum_str}</span>
        </td>
        <td style="padding: 11px 6px; text-align: right; color: #0369a1; font-weight: 600;">
          {m60_str}<br><span style="font-size: 11px; color: #64748b; font-weight: 400;">{m120_str}</span>
        </td>
        <td style="padding: 11px 6px; text-align: right; color: #334155;">{trust_str}</td>
        <td style="padding: 11px 6px; text-align: right; color: #2563eb; font-weight: 700;">{score_str}</td>
        <td style="padding: 11px 6px; text-align: right; font-weight: 700; color: #0f172a;">{shares_str}</td>
        <td style="padding: 11px 8px; text-align: right; font-weight: 700; color: #0f172a;">{int(row['預估投入(元)']):,} 元</td>
      </tr>
    """

    cards = regime["macro_cards"]
    ai_section = ""
    if ai_brief_html:
        ai_section = f"""
    <!-- AI 研究員質化補強區塊（僅供輔助判讀，不推翻量化開關與排名） -->
    <div style="padding: 18px 26px; background-color: #fefce8; border-top: 1px solid #fde68a;">
      <div style="font-size: 14px; font-weight: 700; color: #854d0e; margin-bottom: 8px;">
        🤖 Antigravity AI 質化研究與風險雷達（輔助參考，嚴守上方量化紀律）
      </div>
      <div style="font-size: 13px; color: #334155; line-height: 1.7; background: #ffffff; border: 1px solid #fde68a; border-radius: 6px; padding: 14px 16px;">
        {ai_brief_html}
      </div>
    </div>
"""

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8">
</head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Noto Sans TC', sans-serif; background-color: #f1f5f9; padding: 20px; margin: 0;">
  <div style="max-width: 1120px; margin: 0 auto; background-color: #ffffff; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);">

    <!-- 頂部標題 -->
    <div style="background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%); color: #ffffff; padding: 22px 26px;">
      <h2 style="margin: 0 0 6px 0; font-size: 21px;">📊 台股雙引擎量化週報 v4.1｜50% 0050 擇時 ＋ 50% 龍頭動能 Top {TOP_N}</h2>
      <p style="margin: 0; font-size: 13px; color: #cbd5e1;">
        產生時間：{run_date} &nbsp;|&nbsp; 總預算：{TOTAL_BUDGET:,} 元 &nbsp;|&nbsp; 三因子：純複合動能 45% ／ 持續營收 35% ／ 投信{market_info['chip_days_count']}日籌碼 20%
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
    <div style="padding: 20px 26px; overflow-x: auto;">
      <div style="font-size: 14px; font-weight: 700; color: #0f172a; margin-bottom: 10px;">
        📌 本期雙引擎配置、觀察名單與零股試算清單
      </div>
      <table style="width: 100%; border-collapse: collapse; min-width: 940px; font-size: 13px;">
        <thead>
          <tr style="background-color: #e2e8f0; color: #1e293b;">
            <th style="padding: 10px 8px; text-align: center;">部位角色</th>
            <th style="padding: 10px 6px; text-align: center;">代號</th>
            <th style="padding: 10px 6px; text-align: left;">名稱</th>
            <th style="padding: 10px 6px; text-align: right;">收盤價</th>
            <th style="padding: 10px 6px; text-align: right;">建議買進價</th>
            <th style="padding: 10px 6px; text-align: right;">季線(60MA)</th>
            <th style="padding: 10px 6px; text-align: right;">20%災難底線</th>
            <th style="padding: 10px 6px; text-align: right;">營收成長</th>
            <th style="padding: 10px 6px; text-align: right;">60/120日動能</th>
            <th style="padding: 10px 6px; text-align: right;">投信{market_info['chip_days_count']}日累計</th>
            <th style="padding: 10px 6px; text-align: right;">評分</th>
            <th style="padding: 10px 6px; text-align: right;">建議股數</th>
            <th style="padding: 10px 8px; text-align: right;">預估金額</th>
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
{ai_section}
    <!-- 輔助總經儀表板（僅供參考，不干擾 0050 主開關） -->
    <div style="padding: 16px 26px 20px 26px; background-color: #f8fafc; border-top: 1px solid #e2e8f0;">
      <div style="font-size: 13px; font-weight: 700; color: #334155; margin-bottom: 10px;">
        🧭 輔助總經與市場情緒儀表板（僅供人工參考，不干擾上方 0050 主控開關）
      </div>
      <table style="width: 100%; border-collapse: separate; border-spacing: 8px 0; margin: 0 -8px;">
        <tr>
          <td style="width: 25%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['breadth']['color']}; border-radius: 6px; padding: 10px; vertical-align: top;">
            <div style="font-size: 11px; color: #64748b;">台股內部寬度</div>
            <div style="font-size: 13px; font-weight: 700; color: {cards['breadth']['color']}; margin: 3px 0;">{cards['breadth']['title']}</div>
            <div style="font-size: 11px; color: #475569;">{cards['breadth']['detail']}</div>
          </td>
          <td style="width: 25%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['fx']['color']}; border-radius: 6px; padding: 10px; vertical-align: top;">
            <div style="font-size: 11px; color: #64748b;">外資熱錢 (台幣)</div>
            <div style="font-size: 13px; font-weight: 700; color: {cards['fx']['color']}; margin: 3px 0;">{cards['fx']['title']}</div>
            <div style="font-size: 11px; color: #475569;">{cards['fx']['detail']}</div>
          </td>
          <td style="width: 25%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['us_tech']['color']}; border-radius: 6px; padding: 10px; vertical-align: top;">
            <div style="font-size: 11px; color: #64748b;">美股科技 (費半/TSM)</div>
            <div style="font-size: 13px; font-weight: 700; color: {cards['us_tech']['color']}; margin: 3px 0;">{cards['us_tech']['title']}</div>
            <div style="font-size: 11px; color: #475569;">{cards['us_tech']['detail']}</div>
          </td>
          <td style="width: 25%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['risk']['color']}; border-radius: 6px; padding: 10px; vertical-align: top;">
            <div style="font-size: 11px; color: #64748b;">風險情緒 (VIX/美債)</div>
            <div style="font-size: 13px; font-weight: 700; color: {cards['risk']['color']}; margin: 3px 0;">{cards['risk']['title']}</div>
            <div style="font-size: 11px; color: #475569;">{cards['risk']['detail']}</div>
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
    <div style="padding: 14px 26px; background-color: #f1f5f9; border-top: 1px solid #e2e8f0; font-size: 12px; color: #475569; line-height: 1.6;">
      <strong>執行紀律備忘：</strong>
      1. 衛星股依 5 年實證取消 12% 緊停損與固定停利上限，避免在主升段遭洗盤；僅以 20% 災難底線防範極端黑天鵝。&nbsp;
      2. 「建議買進價（區間）」係依月線乖離分級、5/10/20 日均線支撐與 14 日 ATR 波動自動換算並對齊台股合法檔位；空手避險模式下僅供後續大盤站回月線／半年線後承接參考，當期仍維持 0% 留現金。&nbsp;
      3. 資料日期：TWSE 籌碼 {market_info['latest_twse_date']}（累計 {market_info['chip_days_count']} 交易日）｜Yahoo 報價 {regime['yf_latest_date']}｜上櫃連線：{market_info['tpex_status']}
    </div>
  </div>
</body>
</html>
"""


def run_picker(output_dir: str = ".", ai_brief_html: str | None = None) -> dict:
    """執行完整 v4.1 雙引擎選股流程，匯出 CSV、HTML 週報與結構化 JSON 摘要"""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    market_info = load_market_data()
    regime = evaluate_market_regime(market_info)
    sat_picks, sat_filter_note = select_satellite_stocks(
        market_info["all_stocks"],
        regime,
        market_info["chip_days_count"],
    )
    display_df, stats = build_portfolio_table(regime, sat_picks)

    print("\n5/5 === v4.1 架構 1（50% 0050 擇時 + 50% 龍頭動能）最終配置清單 ===")
    print(f"主開關狀態：{regime['switch_title']}")
    print(f"資料日期：TWSE 籌碼 {market_info['latest_twse_date']}（{market_info['chip_days_count']} 日累計）｜Yahoo {regime['yf_latest_date']}")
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
    )
    html_path.write_text(html_content, encoding="utf-8")

    now_tw = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
    summary_payload = {
        "version": "4.1",
        "generated_at_tw": now_tw.strftime("%Y-%m-%d %H:%M:%S"),
        "is_rebalance_week": 14 <= now_tw.day <= 20,
        "data_dates": {
            "twse_chips": market_info["latest_twse_date"],
            "chip_lookback_days": market_info["chip_days_count"],
            "yfinance_0050": regime["yf_latest_date"],
            "tpex_status": market_info["tpex_status"],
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
        "portfolio": display_df.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已成功匯出 {csv_path}、{html_path} 與 {json_path}")
    return summary_payload


if __name__ == "__main__":
    run_picker()
