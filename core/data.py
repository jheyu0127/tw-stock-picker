"""統一外部資料存取層（core/data.py）。

集中管理所有外部 HTTP / API 請求（TWSE、TPEx、FinMind、Yahoo v8 / yfinance、TDCC），
提供一致的重試（指數退避）、執行緒安全 TTL 記憶體快取、timeout 設定、結構化日誌與
`DataHealthTracker` 異常紀錄，消除各腳本重複實作與靜默吞錯問題。
"""
from __future__ import annotations

import csv
import datetime
import io
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from core.config import DEFAULT_HTTP_HEADERS, now_tw, roc_to_iso
from core.health import DataHealthTracker, record_data_issue
from core.logging_utils import get_logger

logger = get_logger("core.data")

FINMIND_API_URL = "https://api.finmindtrade.com/api/v4/data"
DEFAULT_HTTP_TIMEOUT = 25.0
DEFAULT_YF_TIMEOUT = 12.0
DEFAULT_FM_TIMEOUT = 15.0
DEFAULT_CACHE_TTL_SEC = 300.0
TRUST_LOOKBACK_DAYS = 5
YF_MAX_WORKERS = 6

_THREAD_LOCAL = threading.local()
_CACHE_LOCK = threading.Lock()
_MEMORY_CACHE: dict[tuple[Any, ...], tuple[float, Any]] = {}


def _get_http_session() -> requests.Session:
    """回傳每個執行緒獨立的 requests.Session（兼顧連線複用與執行緒安全）。"""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(DEFAULT_HTTP_HEADERS)
        _THREAD_LOCAL.session = sess
    return sess


def clear_cache() -> None:
    """清空記憶體快取（供單元測試或強制刷新使用）。"""
    with _CACHE_LOCK:
        _MEMORY_CACHE.clear()


def _cache_get(key: tuple[Any, ...], ttl_sec: float) -> tuple[bool, Any]:
    if ttl_sec <= 0:
        return False, None
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _MEMORY_CACHE.get(key)
        if entry is None:
            return False, None
        expires_at, value = entry
        if now >= expires_at:
            _MEMORY_CACHE.pop(key, None)
            return False, None
        if isinstance(value, pd.DataFrame):
            return True, value.copy()
        return True, value


def _cache_set(key: tuple[Any, ...], value: Any, ttl_sec: float) -> None:
    if ttl_sec <= 0:
        return
    stored = value.copy() if isinstance(value, pd.DataFrame) else value
    with _CACHE_LOCK:
        _MEMORY_CACHE[key] = (time.monotonic() + ttl_sec, stored)


# ==========================================
# 通用資料解析輔助
# ==========================================
def to_num(series: pd.Series) -> pd.Series:
    """將含逗號與正負號的文字欄位安全轉為數值。"""
    return pd.to_numeric(
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("+", "", regex=False)
        .str.strip(),
        errors="coerce",
    )


def find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    """尋找必要欄位（支援官方 API 多種欄位命名）。"""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"找不到預期欄位 {candidates}，目前欄位為：{list(df.columns)}")


def find_col_optional(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """尋找選用欄位，找不到則回傳 None。"""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def parse_par_value(val: Any) -> float:
    """解析上市櫃公司每股面額字串（例如「新台幣 10.0000元」），無法辨識時預設 10.0 元。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 10.0
    m = re.search(r"(\d+(?:\.\d+)?)", str(val).replace(",", ""))
    if m:
        parsed = float(m.group(1))
        if 0.01 <= parsed <= 1000.0:
            return parsed
    return 10.0


def extract_ohlcv(hist: pd.DataFrame | None) -> pd.DataFrame:
    """相容新版 yfinance MultiIndex，統一轉為單層 Open/High/Low/Close/Volume。"""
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


# ==========================================
# 統一 HTTP / FinMind / Yahoo 抓取核心
# ==========================================
def fetch_json(
    url: str,
    *,
    retries: int = 3,
    delay: float = 2.0,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    use_cache: bool = True,
    cache_ttl: float = DEFAULT_CACHE_TTL_SEC,
    headers: dict[str, str] | None = None,
) -> Any:
    """帶指數退避重試與 TTL 快取的 JSON 抓取工具。"""
    cache_key = ("json", url)
    if use_cache:
        hit, cached = _cache_get(cache_key, cache_ttl)
        if hit:
            return cached

    sess = _get_http_session()
    req_headers = headers or DEFAULT_HTTP_HEADERS
    last_err: Exception | None = None
    attempts = max(1, int(retries))
    for attempt in range(1, attempts + 1):
        try:
            resp = sess.get(url, headers=req_headers, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            if use_cache:
                _cache_set(cache_key, payload, cache_ttl)
            return payload
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            logger.warning("[重試 %d/%d] JSON 抓取失敗：%s -> %s", attempt, attempts, url, exc)
            if attempt < attempts and delay > 0:
                time.sleep(delay * (2 ** (attempt - 1)))
    assert last_err is not None
    raise last_err


def fetch_text(
    url: str,
    *,
    retries: int = 2,
    delay: float = 1.5,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    encoding: str | None = None,
    use_cache: bool = True,
    cache_ttl: float = DEFAULT_CACHE_TTL_SEC,
    headers: dict[str, str] | None = None,
) -> str:
    """帶重試與 TTL 快取的純文字／CSV／XML 抓取工具。"""
    cache_key = ("text", url)
    if use_cache:
        hit, cached = _cache_get(cache_key, cache_ttl)
        if hit:
            return str(cached)

    sess = _get_http_session()
    req_headers = headers or DEFAULT_HTTP_HEADERS
    last_err: Exception | None = None
    attempts = max(1, int(retries))
    for attempt in range(1, attempts + 1):
        try:
            resp = sess.get(url, headers=req_headers, timeout=timeout)
            resp.raise_for_status()
            if encoding:
                resp.encoding = encoding
            text = resp.text
            if use_cache:
                _cache_set(cache_key, text, cache_ttl)
            return text
        except requests.RequestException as exc:
            last_err = exc
            logger.warning("[重試 %d/%d] 文字抓取失敗：%s -> %s", attempt, attempts, url, exc)
            if attempt < attempts and delay > 0:
                time.sleep(delay * (2 ** (attempt - 1)))
    assert last_err is not None
    raise last_err


def fetch_finmind_dataset(
    dataset: str,
    data_id: str,
    start_date: str,
    *,
    retries: int = 2,
    timeout: float = DEFAULT_FM_TIMEOUT,
    use_cache: bool = True,
    cache_ttl: float = DEFAULT_CACHE_TTL_SEC,
    tracker: DataHealthTracker | None = None,
) -> list[dict[str, Any]]:
    """透過 FinMind v4 REST API 抓取單一標的資料集（自動帶入 FINMIND_TOKEN、限流偵測與快取）。"""
    clean_id = str(data_id).strip()
    cache_key = ("finmind", dataset, clean_id, start_date)
    if use_cache:
        hit, cached = _cache_get(cache_key, cache_ttl)
        if hit:
            return list(cached)

    token = os.environ.get("FINMIND_TOKEN", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    params = {
        "dataset": dataset,
        "data_id": clean_id,
        "start_date": start_date,
    }
    sess = _get_http_session()
    attempts = max(1, int(retries))
    last_reason = ""
    for attempt in range(1, attempts + 1):
        try:
            resp = sess.get(FINMIND_API_URL, headers=headers, params=params, timeout=timeout)
            if resp.status_code == 200:
                payload = resp.json()
                if payload.get("msg") == "success":
                    rows = payload.get("data") or []
                    if use_cache:
                        _cache_set(cache_key, rows, cache_ttl)
                    return list(rows)
                last_reason = f"msg={payload.get('msg')}"
            elif resp.status_code == 402:
                record_data_issue(
                    "FinMind",
                    f"API 觸及免費配額上限（HTTP 402，資料集 {dataset}）",
                    severity="warning",
                    impact="部分籌碼／財報／融資體檢或尾端補齊將降級略過",
                    tracker=tracker,
                )
                return []
            else:
                last_reason = f"HTTP {resp.status_code}"
        except (requests.RequestException, ValueError) as exc:
            last_reason = str(exc)
            logger.warning(
                "[FinMind 重試 %d/%d] %s(%s) 失敗：%s",
                attempt,
                attempts,
                dataset,
                clean_id,
                exc,
            )
        if attempt < attempts:
            time.sleep(0.6 * attempt)

    if last_reason:
        logger.warning("FinMind %s(%s) 抓取失敗：%s", dataset, clean_id, last_reason)
    return []


def fetch_yahoo_chart_direct(
    ticker: str,
    period: str = "1y",
    *,
    retries: int = 3,
    timeout: float = DEFAULT_YF_TIMEOUT,
    start_ts: int | None = None,
    end_ts: int | None = None,
    use_cache: bool = True,
    cache_ttl: float = DEFAULT_CACHE_TTL_SEC,
) -> pd.DataFrame:
    """透過 Yahoo Finance v8 Chart API 抓取還原 OHLCV（支援 range 或 period1/period2 與 TTL 快取）。"""
    cache_key = ("yahoo_v8", ticker, period, start_ts, end_ts)
    if use_cache:
        hit, cached = _cache_get(cache_key, cache_ttl)
        if hit:
            return cached

    encoded = quote(ticker, safe="")
    if start_ts is not None and end_ts is not None:
        query = f"period1={int(start_ts)}&period2={int(end_ts)}&interval=1d"
    else:
        query = f"range={period}&interval=1d"
    urls = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?{query}",
        f"https://query2.finance.yahoo.com/v8/finance/chart/{encoded}?{query}",
    ]
    sess = _get_http_session()
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        url = urls[attempt % len(urls)]
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code != 200:
                logger.debug("Yahoo v8 %s 回傳 HTTP %s", ticker, resp.status_code)
                if attempt < attempts - 1:
                    time.sleep(0.4 * (attempt + 1))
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
                if use_cache:
                    _cache_set(cache_key, df, cache_ttl)
                return df
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            logger.debug("Yahoo v8 %s 第 %d 次失敗：%s", ticker, attempt + 1, exc)
            if attempt < attempts - 1:
                time.sleep(0.5 * (attempt + 1))
    return pd.DataFrame()


def fetch_ohlcv_retry(
    ticker: str,
    period: str = "1y",
    retries: int = 3,
    *,
    tracker: DataHealthTracker | None = None,
) -> pd.DataFrame:
    """優先使用高速 Yahoo v8 Chart API 取得還原日 K，失敗時自動降級使用 yfinance。"""
    df = fetch_yahoo_chart_direct(ticker, period=period, retries=retries)
    if not df.empty:
        return df
    for attempt in range(1, max(2, retries)):
        try:
            raw = yf.download(ticker, period=period, progress=False, auto_adjust=True, threads=False)
            df = extract_ohlcv(raw)
            if not df.empty:
                logger.info("Yahoo v8 失敗後已由 yfinance 備援取得 %s", ticker)
                return df
        except Exception as exc:  # noqa: BLE001
            logger.warning("[yfinance 備援 %d] 抓取 %s 失敗：%s", attempt, ticker, exc)
        time.sleep(1.0)
    record_data_issue(
        "Yahoo Finance",
        f"標的 {ticker} 無法自 Yahoo v8 與 yfinance 取得日 K",
        severity="warning",
        impact="該標的將略過或降級以 FinMind 備援",
        tracker=tracker,
    )
    return pd.DataFrame()


def fetch_ohlcv_batch(
    tickers: list[str],
    period: str = "1y",
    max_workers: int = YF_MAX_WORKERS,
    *,
    tracker: DataHealthTracker | None = None,
) -> dict[str, pd.DataFrame]:
    """多執行緒連線池批次抓取多檔還原日 K 線，並記錄異常缺失比率。"""
    result: dict[str, pd.DataFrame] = {}
    unique_tickers = list(dict.fromkeys(tickers))
    if not unique_tickers:
        return result

    failed_tickers: list[str] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_tickers))) as pool:
        future_map = {
            pool.submit(fetch_yahoo_chart_direct, tk, period, retries=3): tk
            for tk in unique_tickers
        }
        for fut in as_completed(future_map):
            tk = future_map[fut]
            try:
                df_tk = fut.result()
                if not df_tk.empty:
                    result[tk] = df_tk
                else:
                    failed_tickers.append(tk)
            except Exception as exc:  # noqa: BLE001
                logger.warning("批次抓取 %s 發生例外：%s", tk, exc)
                failed_tickers.append(tk)

    if failed_tickers and len(unique_tickers) >= 3:
        fail_ratio = len(failed_tickers) / len(unique_tickers)
        if fail_ratio >= 0.20:
            sample = ", ".join(sorted(failed_tickers)[:5])
            record_data_issue(
                "Yahoo Finance 批次報價",
                f"{len(failed_tickers)}/{len(unique_tickers)} 檔標的無法取得歷史日 K（例：{sample}）",
                severity="error" if fail_ratio >= 0.50 else "warning",
                impact="部分候選股或總經指標未納入本次計算",
                tracker=tracker,
            )
    return result


def sync_ohlcv_with_finmind(
    df: pd.DataFrame | None,
    code: str,
    *,
    period_fallback_days: int = 400,
    tracker: DataHealthTracker | None = None,
) -> tuple[pd.DataFrame, str]:
    """以 FinMind TaiwanStockPrice 補齊 Yahoo 日 K 尾端最新交易日（Yahoo 空白時則完整降級抓取）。"""
    clean_code = str(code).strip()
    if df is None or df.empty:
        start_s = (datetime.date.today() - datetime.timedelta(days=period_fallback_days)).strftime("%Y-%m-%d")
        rows = fetch_finmind_dataset("TaiwanStockPrice", clean_code, start_s, tracker=tracker)
        if not rows:
            return pd.DataFrame(), "無法取得"
        recs = []
        for r in rows:
            c = pd.to_numeric(r.get("close"), errors="coerce")
            if pd.notna(c) and float(c) > 0:
                recs.append(
                    {
                        "Date": pd.to_datetime(r.get("date")),
                        "Open": float(pd.to_numeric(r.get("open"), errors="coerce") or c),
                        "High": float(pd.to_numeric(r.get("max"), errors="coerce") or c),
                        "Low": float(pd.to_numeric(r.get("min"), errors="coerce") or c),
                        "Close": float(c),
                        "Volume": float(pd.to_numeric(r.get("Trading_Volume"), errors="coerce") or 0.0),
                    }
                )
        if not recs:
            return pd.DataFrame(), "無法取得"
        out_df = pd.DataFrame(recs).set_index("Date").sort_index()
        out_df = out_df[~out_df.index.duplicated(keep="last")]
        return out_df, "FinMind"

    last_yf_dt = pd.to_datetime(df.index.max())
    start_str = (last_yf_dt - datetime.timedelta(days=5)).strftime("%Y-%m-%d")
    rows = fetch_finmind_dataset("TaiwanStockPrice", clean_code, start_str, tracker=tracker)
    if not rows:
        return df, "Yahoo"

    new_rows = []
    for r in rows:
        dt = pd.to_datetime(r.get("date"))
        close_v = pd.to_numeric(r.get("close"), errors="coerce")
        if dt > last_yf_dt and pd.notna(close_v) and float(close_v) > 0:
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
        return df, "Yahoo（已同步）"

    add_df = pd.DataFrame(new_rows).set_index("Date")
    merged = pd.concat([df, add_df]).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    synced_dt = merged.index.max().strftime("%Y-%m-%d")
    logger.info(
        "[%s 同步] 已透過 FinMind 補齊 %d 個最新交易日（最新至 %s，收盤 %.2f）",
        clean_code,
        len(new_rows),
        synced_dt,
        float(merged["Close"].iloc[-1]),
    )
    return merged, f"Yahoo＋FinMind補齊至 {synced_dt}"


def sync_0050_with_finmind(
    df0050: pd.DataFrame,
    *,
    tracker: DataHealthTracker | None = None,
) -> tuple[pd.DataFrame, str]:
    """使用 FinMind TaiwanStockPrice 補齊 0050.TW 尾端最新交易日，解決 Yahoo 報價延遲。"""
    if df0050 is None or df0050.empty:
        return df0050, "Yahoo"
    return sync_ohlcv_with_finmind(df0050, "0050", tracker=tracker)


# ==========================================
# 官方市場資料（TWSE / TPEx / TDCC / 除權息 / FinMind 籌碼體檢）
# ==========================================
def fetch_issued_shares_table(*, tracker: DataHealthTracker | None = None) -> pd.DataFrame:
    """從 TWSE/TPEx 官方基本資料取得實收資本額與每股面額，計算全市場總發行股數。"""
    frames: list[pd.DataFrame] = []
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
    except Exception as exc:  # noqa: BLE001
        record_data_issue(
            "TWSE 股本表",
            f"上市股本資料取得失敗：{exc}",
            severity="warning",
            impact="上市龍頭池可能降級以成交金額排序",
            tracker=tracker,
        )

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
    except Exception as exc:  # noqa: BLE001
        record_data_issue(
            "TPEx 股本表",
            f"上櫃股本資料取得失敗：{exc}",
            severity="warning",
            impact="上櫃個股總市值欄位將顯示缺漏",
            tracker=tracker,
        )

    if not frames:
        return pd.DataFrame(columns=["Code", "SharesIssued"])
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["Code"])
    return out[out["SharesIssued"] > 0]


def fetch_exchange_alerts(*, tracker: DataHealthTracker | None = None) -> tuple[set[str], set[str]]:
    """抓取 TWSE 與 TPEx 官方最新「注意股」與「處置股」代號集合。"""
    notice_codes: set[str] = set()
    punish_codes: set[str] = set()
    endpoints = [
        ("TWSE 注意股", "https://openapi.twse.com.tw/v1/announcement/notice", ["Code"], notice_codes),
        ("TWSE 處置股", "https://openapi.twse.com.tw/v1/announcement/punish", ["Code"], punish_codes),
        ("TPEx 注意股", "https://www.tpex.org.tw/openapi/v1/tpex_trading_warning_information", ["SecuritiesCompanyCode", "Code"], notice_codes),
        ("TPEx 處置股", "https://www.tpex.org.tw/openapi/v1/tpex_disposal_information", ["SecuritiesCompanyCode", "Code"], punish_codes),
    ]
    for label, url, code_keys, target_set in endpoints:
        try:
            rows = fetch_json(url, retries=2, delay=1.5)
            if isinstance(rows, list):
                for item in rows:
                    for ck in code_keys:
                        if item.get(ck):
                            target_set.add(str(item[ck]).strip())
                            break
        except Exception as exc:  # noqa: BLE001
            record_data_issue(
                label,
                f"官方警示名單讀取失敗：{exc}",
                severity="warning",
                impact="對應市場之注意／處置標記可能不完整",
                tracker=tracker,
            )
    return notice_codes, punish_codes


def fetch_twse_multiday_chips(
    lookback_days: int = TRUST_LOOKBACK_DAYS,
    *,
    tracker: DataHealthTracker | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """抓取上市（TWSE T86）近 N 個交易日之累計投信與外資買賣超股數，並回傳有效交易日列表（YYYYMMDD）。"""
    empty_df = pd.DataFrame(columns=["Code", "TrustNet", "TrustNet5D", "TrustBuyDays5D", "ForeignNet", "ForeignNet5D"])
    try:
        latest_raw = fetch_json("https://www.twse.com.tw/rwd/zh/fund/T86?response=json&selectType=ALLBUT0999")
    except Exception as exc:  # noqa: BLE001
        record_data_issue(
            "TWSE 三大法人(T86)",
            f"上市三大法人最新資料取得失敗：{exc}",
            severity="warning",
            impact="上市投信／外資 5 日買賣超將為 0",
            tracker=tracker,
        )
        return empty_df, []

    if not (isinstance(latest_raw, dict) and latest_raw.get("data") and latest_raw.get("fields")):
        record_data_issue(
            "TWSE 三大法人(T86)",
            "回傳內容缺少 data/fields",
            severity="warning",
            impact="上市法人籌碼欄位缺漏",
            tracker=tracker,
        )
        return empty_df, []

    latest_date_str = str(latest_raw.get("date", "")).strip()
    if not (len(latest_date_str) == 8 and latest_date_str.isdigit()):
        return empty_df, []

    def parse_t86(raw_json: dict[str, Any]) -> pd.DataFrame:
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
                delay=1.5,
            )
            if isinstance(raw_d, dict) and raw_d.get("stat") == "OK" and raw_d.get("data") and raw_d.get("fields"):
                daily_frames.append((ymd, parse_t86(raw_d)))
        except Exception as exc:  # noqa: BLE001
            logger.debug("TWSE T86 歷史日 %s 取得失敗（可能為休市日）：%s", ymd, exc)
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
    for col in ("TrustNet", "ForeignNet", "TrustNet5D", "ForeignNet5D"):
        out[col] = out[col].fillna(0.0)
    out["TrustBuyDays5D"] = out["TrustBuyDays5D"].fillna(0).astype(int)
    return out, valid_dates


def fetch_tpex_multiday_chips(
    valid_dates_ymd: list[str],
    tpex_base: str = "https://www.tpex.org.tw/openapi/v1",
    *,
    tracker: DataHealthTracker | None = None,
) -> pd.DataFrame:
    """抓取上櫃（TPEx）近 N 個交易日累計投信與外資買賣超股數；失敗時降級為 OpenAPI 單日。"""
    empty_df = pd.DataFrame(columns=["Code", "TrustNet", "TrustNet5D", "TrustBuyDays5D", "ForeignNet", "ForeignNet5D"])
    daily_frames: list[pd.DataFrame] = []

    for ymd in valid_dates_ymd:
        date_slash = f"{ymd[:4]}/{ymd[4:6]}/{ymd[6:8]}"
        url = f"https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade?type=Daily&sect=EW&date={date_slash}&response=json"
        try:
            raw = fetch_json(url, retries=2, delay=1.5)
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
        except Exception as exc:  # noqa: BLE001
            logger.debug("TPEx 三大法人 %s 取得失敗：%s", ymd, exc)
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
        for col in ("TrustNet", "ForeignNet", "TrustNet5D", "ForeignNet5D"):
            out[col] = out[col].fillna(0.0)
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
            record_data_issue(
                "TPEx 三大法人",
                "多日法人表失敗，已降級使用 OpenAPI 單日資料",
                severity="warning",
                impact="上櫃 5 日累計籌碼僅反映最新單日",
                tracker=tracker,
            )
            return fb
    except Exception as exc:  # noqa: BLE001
        record_data_issue(
            "TPEx 三大法人",
            f"上櫃三大法人多日與單日 API 皆失敗：{exc}",
            severity="warning",
            impact="上櫃法人買賣超欄位將為 0",
            tracker=tracker,
        )

    return empty_df


def fetch_tdcc_major_holders(
    *,
    tracker: DataHealthTracker | None = None,
) -> tuple[dict[str, dict[str, float]], str]:
    """透過集保結算所（TDCC）官方免費 OpenData 取得全市場最新 400 張／1,000 張大戶持股比例。"""
    url = "https://opendata.tdcc.com.tw/getOD.ashx?id=1-5"
    try:
        text = fetch_text(url, retries=2, delay=1.5, timeout=20.0, encoding="utf-8-sig")
        if not text:
            record_data_issue(
                "TDCC 集保大戶",
                "集保大戶表回傳空白",
                severity="warning",
                impact="報表 400/1000 張大戶欄位將顯示 —",
                tracker=tracker,
            )
            return {}, ""
        reader = csv.reader(io.StringIO(text))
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
    except Exception as exc:  # noqa: BLE001
        record_data_issue(
            "TDCC 集保大戶",
            f"集保大戶表暫時無法取得：{exc}",
            severity="warning",
            impact="報表 400/1000 張大戶欄位將顯示 —",
            tracker=tracker,
        )
        return {}, ""


def fetch_upcoming_exdiv(
    start_date: datetime.date,
    end_date_str: str,
    *,
    tracker: DataHealthTracker | None = None,
) -> dict[str, str]:
    """抓取 TWSE（TWT48U_ALL）與 TPEx（tpex_exright_prepost）指定日期區間內除權息預告。"""
    start_str = start_date.strftime("%Y-%m-%d")
    exdiv_map: dict[str, str] = {}

    try:
        rows_l = fetch_json("https://openapi.twse.com.tw/v1/exchangeReport/TWT48U_ALL", retries=2, delay=1.5)
        for r in rows_l:
            code = str(r.get("Code", "")).strip()
            ex_dt = roc_to_iso(r.get("Date", ""))
            if not (code and ex_dt and start_str <= ex_dt <= end_date_str):
                continue
            kind = str(r.get("Exdividend", "除權息")).strip() or "除權息"
            if kind in ("息", "權", "權息"):
                kind = f"除{kind}"
            cash = pd.to_numeric(str(r.get("CashDividend", "")).replace(",", ""), errors="coerce")
            cash_txt = f"({float(cash):.2f}元)" if (pd.notna(cash) and float(cash) > 0) else ""
            exdiv_map[code] = f"📅 {ex_dt} {kind}{cash_txt}"
    except Exception as exc:  # noqa: BLE001
        record_data_issue(
            "TWSE 除權息預告",
            f"上市除權息預告表讀取失敗：{exc}",
            severity="warning",
            impact="上市標的除權息預告可能缺漏",
            tracker=tracker,
        )

    try:
        rows_o = fetch_json("https://www.tpex.org.tw/openapi/v1/tpex_exright_prepost", retries=2, delay=1.5)
        for r in rows_o:
            code = str(r.get("SecuritiesCompanyCode", "")).strip()
            ex_dt = roc_to_iso(r.get("ExRrightsExDividendDate", ""))
            if not (code and ex_dt and start_str <= ex_dt <= end_date_str):
                continue
            kind = str(r.get("ExRrightsExDividend", "除權息")).strip() or "除權息"
            cash = pd.to_numeric(str(r.get("CashDividend", "")).replace(",", ""), errors="coerce")
            cash_txt = f"({float(cash):.2f}元)" if (pd.notna(cash) and float(cash) > 0) else ""
            exdiv_map[code] = f"📅 {ex_dt} {kind}{cash_txt}"
    except Exception as exc:  # noqa: BLE001
        record_data_issue(
            "TPEx 除權息預告",
            f"上櫃除權息預告表讀取失敗：{exc}",
            severity="warning",
            impact="上櫃標的除權息預告可能缺漏",
            tracker=tracker,
        )

    return exdiv_map


def fetch_upcoming_exdiv_30d(
    days_ahead: int = 30,
    *,
    tracker: DataHealthTracker | None = None,
) -> dict[str, str]:
    """抓取未來 days_ahead 天內上市櫃除權息預告。"""
    today_d = now_tw().date()
    end_str = (today_d + datetime.timedelta(days=days_ahead)).strftime("%Y-%m-%d")
    return fetch_upcoming_exdiv(today_d, end_str, tracker=tracker)


def fetch_twse_latest_daily_quotes(
    *,
    tracker: DataHealthTracker | None = None,
) -> tuple[pd.DataFrame, str, str]:
    """取得最新當日上市（TWSE）全市場收盤行情（優先即時盤後 MI_INDEX，自動與 OpenAPI 比對日期取最新）。"""
    rwd_df = pd.DataFrame()
    rwd_date = ""
    try:
        j = fetch_json(
            "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?type=ALLBUT0999&response=json",
            retries=2,
            delay=1.5,
        )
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
                signed_chg = np.where(
                    sign_s.str.contains("-"),
                    -diff_s.abs(),
                    np.where(sign_s.str.contains(r"\+"), diff_s.abs(), diff_s),
                )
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
    except Exception as exc:  # noqa: BLE001
        logger.warning("TWSE RWD MI_INDEX 讀取失敗，將嘗試 OpenAPI 備援：%s", exc)

    today_tw_iso = now_tw().strftime("%Y-%m-%d")
    if not rwd_df.empty and rwd_date >= today_tw_iso:
        return rwd_df, rwd_date, "TWSE_MI_INDEX"

    oa_df = pd.DataFrame()
    oa_date = ""
    try:
        rows_oa = fetch_json("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", retries=2, delay=1.5)
        if isinstance(rows_oa, list) and rows_oa:
            oa_date = roc_to_iso(rows_oa[0].get("Date", ""))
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
    except Exception as exc:  # noqa: BLE001
        logger.warning("TWSE OpenAPI STOCK_DAY_ALL 讀取失敗：%s", exc)

    if not rwd_df.empty and (oa_df.empty or rwd_date >= oa_date):
        return rwd_df, rwd_date, "TWSE_MI_INDEX"
    if not oa_df.empty:
        record_data_issue(
            "TWSE 行情來源",
            "MI_INDEX 暫不可用或落後，已降級使用 STOCK_DAY_ALL OpenAPI",
            severity="warning",
            impact="若盤後尚未換日，部分個股收盤價可能較晚更新",
            tracker=tracker,
        )
        return oa_df, oa_date, "TWSE_OPENAPI"
    raise RuntimeError("無法從 TWSE MI_INDEX 或 OpenAPI 取得上市收盤行情。")


def audit_single_stock_finmind(
    code: str,
    *,
    tracker: DataHealthTracker | None = None,
) -> dict[str, Any]:
    """透過 FinMind 免費 API 取得單一候選股之最新季報、現金流（TTM）與近 10 日融資變化。"""
    today = datetime.date.today()
    fin_start = (today - datetime.timedelta(days=560)).strftime("%Y-%m-%d")
    margin_start = (today - datetime.timedelta(days=35)).strftime("%Y-%m-%d")

    out: dict[str, Any] = {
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

    fin_rows = fetch_finmind_dataset("TaiwanStockFinancialStatements", code, fin_start, tracker=tracker)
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

    cf_rows = fetch_finmind_dataset("TaiwanStockCashFlowsStatement", code, fin_start, tracker=tracker)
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

    mg_rows = fetch_finmind_dataset("TaiwanStockMarginPurchaseShortSale", code, margin_start, tracker=tracker)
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
                    out["MarginChg10DPct"] = (curr_bal / prev_bal - 1.0) * 100.0 if prev_bal >= 100.0 else 0.0

    return out


def audit_candidates_with_finmind(
    codes: list[str],
    *,
    tracker: DataHealthTracker | None = None,
) -> pd.DataFrame:
    """併發對排名前段候選股執行 FinMind 財報、現金流與融資深度體檢。"""
    if not codes:
        return pd.DataFrame(columns=["Code"])
    results: list[dict[str, Any]] = []
    failed_codes: list[str] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(audit_single_stock_finmind, c, tracker=tracker): c for c in codes}
        for fut in as_completed(futs):
            code = futs[fut]
            try:
                res = fut.result()
                results.append(res)
                if not res.get("FinMindOK"):
                    failed_codes.append(code)
            except Exception as exc:  # noqa: BLE001
                logger.warning("FinMind 長線體檢 %s 發生例外：%s", code, exc)
                failed_codes.append(code)

    if len(failed_codes) == len(codes) and codes:
        record_data_issue(
            "FinMind 長線深度體檢",
            f"全部 {len(codes)} 檔候選股皆未取得 FinMind 財報／融資資料",
            severity="warning",
            impact="本業獲利與融資過熱濾網已自動跳過",
            tracker=tracker,
        )
    return pd.DataFrame(results) if results else pd.DataFrame(columns=["Code"])


def _audit_single_short_chips_finmind(
    code: str,
    ohlcv_df: pd.DataFrame | None,
    *,
    tracker: DataHealthTracker | None = None,
) -> dict[str, Any]:
    """透過 FinMind 免費 API 取得短線候選股之 10 日融資變化、最新 1 日當沖比（%）與近 5 日借券費率（%）。"""
    today = datetime.date.today()
    margin_start = (today - datetime.timedelta(days=35)).strftime("%Y-%m-%d")
    start_s = (today - datetime.timedelta(days=18)).strftime("%Y-%m-%d")
    out: dict[str, Any] = {
        "Code": code,
        "MarginChg10DPct": np.nan,
        "DayTradePct": np.nan,
        "LendFee5DPct": np.nan,
    }

    mg_rows = fetch_finmind_dataset("TaiwanStockMarginPurchaseShortSale", code, margin_start, tracker=tracker)
    if mg_rows:
        mg_df = pd.DataFrame(mg_rows)
        if not mg_df.empty and "MarginPurchaseTodayBalance" in mg_df.columns:
            mg_df = mg_df.sort_values("date").reset_index(drop=True)
            bals = pd.to_numeric(mg_df["MarginPurchaseTodayBalance"], errors="coerce").dropna()
            if len(bals) >= 2:
                curr_bal = float(bals.iloc[-1])
                prev_bal = float(bals.iloc[max(0, len(bals) - 11)])
                out["MarginChg10DPct"] = (curr_bal / prev_bal - 1.0) * 100.0 if prev_bal >= 100.0 else 0.0

    dt_rows = fetch_finmind_dataset("TaiwanStockDayTrading", code, start_s, tracker=tracker)
    if dt_rows and ohlcv_df is not None and not ohlcv_df.empty and "Volume" in ohlcv_df.columns:
        dt_df = pd.DataFrame(dt_rows)
        if not dt_df.empty and "date" in dt_df.columns and "Volume" in dt_df.columns:
            dt_df["Volume"] = pd.to_numeric(dt_df["Volume"], errors="coerce")
            dt_df = dt_df.dropna(subset=["Volume"]).sort_values("date")
            if not dt_df.empty:
                latest_dt = str(dt_df["date"].iloc[-1])
                dt_vol = float(dt_df[dt_df["date"] == latest_dt]["Volume"].sum())
                tot_vol = np.nan
                try:
                    idx_dates = pd.to_datetime(ohlcv_df.index).strftime("%Y-%m-%d")
                    matches = ohlcv_df.loc[idx_dates == latest_dt, "Volume"]
                    tot_vol = float(matches.iloc[-1]) if not matches.empty else float(ohlcv_df["Volume"].iloc[-1])
                except Exception as exc:  # noqa: BLE001
                    logger.debug("比對 %s 當沖日期成交量失敗，改用最新成交量：%s", code, exc)
                    tot_vol = float(ohlcv_df["Volume"].iloc[-1])
                if np.isfinite(tot_vol) and tot_vol > 0:
                    out["DayTradePct"] = round(min(100.0, max(0.0, (dt_vol / tot_vol) * 100.0)), 1)

    lend_rows = fetch_finmind_dataset("TaiwanStockSecuritiesLending", code, start_s, tracker=tracker)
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
    *,
    tracker: DataHealthTracker | None = None,
) -> dict[str, dict[str, Any]]:
    """併發查詢短線前段候選股之融資、當沖比與借券費率。"""
    if not codes:
        return {}
    out_map: dict[str, dict[str, Any]] = {}
    failed_count = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {
            pool.submit(_audit_single_short_chips_finmind, c, ohlcv_map.get(c), tracker=tracker): c
            for c in codes
        }
        for fut in as_completed(futs):
            code = futs[fut]
            try:
                res = fut.result()
                out_map[res["Code"]] = res
            except Exception as exc:  # noqa: BLE001
                logger.warning("FinMind 短線籌碼體檢 %s 失敗：%s", code, exc)
                failed_count += 1
    if failed_count > 0:
        record_data_issue(
            "FinMind 短線籌碼體檢",
            f"{failed_count}/{len(codes)} 檔短線候選股籌碼查詢例外",
            severity="warning",
            impact="部分標的之當沖／借券／融資警示欄位可能缺漏",
            tracker=tracker,
        )
    return out_map


def load_market_data(
    *,
    trust_lookback_days: int = TRUST_LOOKBACK_DAYS,
    tracker: DataHealthTracker | None = None,
) -> dict[str, Any]:
    """整合上市與上櫃全市場價量、真總市值、估值、營收、近 5 日投信籌碼與官方警示。"""
    logger.info("1/5 讀取上市（TWSE）全市場收盤行情（MI_INDEX 優先）、真總市值、估值、營收與近 5 日投信資料...")
    twse_base = "https://openapi.twse.com.tw/v1"

    twse_q, _twse_quote_date, _twse_quote_src = fetch_twse_latest_daily_quotes(tracker=tracker)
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
    twse_chip, valid_chip_dates = fetch_twse_multiday_chips(trust_lookback_days, tracker=tracker)
    twse_all = twse_all.merge(twse_chip, on="Code", how="left")

    logger.info("2/5 讀取上櫃（TPEx）全市場股價、估值、營收、近 5 日投信與官方注意／處置公告...")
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
        tpex_quote_date = roc_to_iso(df_tpex_p[tp_dt_col].iloc[0]) if (tp_dt_col and not df_tpex_p.empty) else ""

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
        tpex_chip = fetch_tpex_multiday_chips(valid_chip_dates, tpex_base, tracker=tracker)
        tpex_all = tpex_all.merge(tpex_chip, on="Code", how="left")
    except Exception as exc:  # noqa: BLE001
        tpex_status = f"暫時無法連線（已略過上櫃，僅篩選上市）: {exc}"
        record_data_issue(
            "TPEx 上櫃行情",
            f"上櫃全市場資料讀取失敗：{exc}",
            severity="error",
            impact="本期候選池僅涵蓋上市標的，未納入上櫃股",
            tracker=tracker,
        )

    all_stocks = pd.concat([twse_all, tpex_all], ignore_index=True)

    shares_df = fetch_issued_shares_table(tracker=tracker)
    all_stocks = all_stocks.merge(shares_df, on="Code", how="left")
    all_stocks["MarketCapBillion"] = (all_stocks["Close"] * all_stocks["SharesIssued"]) / 1e8

    notice_codes, punish_codes = fetch_exchange_alerts(tracker=tracker)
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
