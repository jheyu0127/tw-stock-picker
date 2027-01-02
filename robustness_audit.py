"""台股雙引擎量化策略 — 零失真零股帳本回測引擎與穩健性審計（robustness_audit.py）。

v5.0 去過度擬合核心升級（修復舊版回測 5 大失真）：
  1. 真實「現金 cash ＋ 持股部位價值／零股股數」漂移帳本（消除固定權重每日免費高賣低買 Bug）
  2. 嚴格 T+1 開盤成交 ＋ 盤中零股單邊滑價（預設 0.20%）＋ 零股手續費（最低 1 元）＋ 3% 免微調門檻（10 萬本金對應 3,000 元）
  3. 20% 極端災難停損改為「T 日收盤觸發 → T+1 日開盤承受隔夜跳空與滑價出場」（消除同日收盤無跳空出場偏誤）
  4. 杜絕缺失 Open 以當日 Close 回填之日內前視偏誤（無有效開盤價或零成交量當日禁止成交、順延處理）
  5. Sharpe 扣除台股無風險利率（預設年化 1.5%），並內建每月 6 個換股日（1/5/10/15/20/25）交錯平均評估

使用方式：
  .\.venv\Scripts\python.exe -u robustness_audit.py
"""

import datetime
import json
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

import free_tw_all_picker as picker
from core.http import FM_SESSION
from core.validation import sanitize_corporate_action_splits

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "backtest_cache"

INITIAL_CAPITAL = 100000.0
BUY_FEE = 0.001425               # 法定手續費率（保守不打折或可選折數；零股低消 1 元）
SELL_FEE = 0.001425
MIN_FEE_TWD = 1.0                # 台股盤中零股最低手續費 1 元
STOCK_TAX = 0.003
ETF_TAX = 0.001
DEFAULT_SLIPPAGE = 0.0020        # 盤中零股保守單邊滑價 0.20%（來回 0.40%）
RF_ANNUAL = 0.015                # 台股年化無風險利率 1.5%（定存／短債基準）
REBAL_MIN_BAND_PCT = 0.03        # 續抱免微調門檻：佔總資產 3%（10 萬本金 = 3,000 元）
DISASTER_SL_PCT = 0.20
MAX_PAIR_CORR = 0.75
MAX_BIAS_60 = 0.35
MIN_AVG_VAL_20 = 100_000_000.0
TRANCHE_DAYS = [1, 5, 10, 15, 20, 25]


@dataclass
class LedgerConfig:
    """零失真帳本回測策略參數設定"""
    name: str
    label_zh: str = ""
    top_n: int = 4
    rank_buffer_n: int = 8
    skip_recent_days: int = 0
    r2_weight: float = 0.25          # 動能因子內部之 60 日 R² 子權重
    w_mom: float = 1.0               # 動能總權重（純價量回測時為 1.0；三因子回測可設 0.45）
    w_rev: float = 0.0               # 月營收成長總權重（三因子回測可設 0.35）
    w_trust: float = 0.0             # 投信籌碼總權重（三因子回測可設 0.20）
    use_margin_filter: bool = False  # 是否啟用「無投信買超且 10 日融資增 > 25%」剔除濾網
    max_margin_10d_pct: float = 25.0
    switch_hyst_pct: float = 0.0
    dynamic_top_k: int = 0           # >0 時啟用歷史當下 60 日均成交額前 K 大動態入池（消滅未來視角選池）
    quantize_odd_lot: bool = True    # 以真實未還原股價模擬零股整數股取整誤差（10 萬本金實務約束）
    rebal_min_band_pct: float = REBAL_MIN_BAND_PCT
    slippage_one_way: float = DEFAULT_SLIPPAGE
    next_open_exec: bool = True
    buy_and_hold_0050: bool = False


def fetch_yahoo_dual_price(ticker: str, period: str = "10y", retries: int = 3) -> pd.DataFrame:
    """抓取 Yahoo v8 日 K，同時保留「還原價 Open/Close（算真實含息報酬）」與「原始價 RawOpen/RawClose（算歷史真實成交額與零股股數）」"""
    encoded = quote(ticker, safe="")
    urls = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?range={period}&interval=1d",
        f"https://query2.finance.yahoo.com/v8/finance/chart/{encoded}?range={period}&interval=1d",
    ]
    for attempt in range(retries):
        url = urls[attempt % len(urls)]
        try:
            resp = picker._YF_SESSION.get(url, timeout=15)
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
            q = (indicators.get("quote") or [{}])[0]
            adj_list = indicators.get("adjclose") or []
            adj_close = adj_list[0].get("adjclose") if adj_list else None
            raw_close = q.get("close")
            if not raw_close:
                return pd.DataFrame()

            tz_name = res.get("meta", {}).get("exchangeTimezoneName", "Asia/Taipei")
            idx = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(tz_name).normalize().tz_localize(None)
            raw_c = pd.to_numeric(raw_close, errors="coerce")
            raw_o = pd.to_numeric(q.get("open"), errors="coerce")
            vol = pd.to_numeric(q.get("volume"), errors="coerce")

            if adj_close and any(v is not None for v in adj_close):
                adj_c = pd.to_numeric(adj_close, errors="coerce")
            else:
                adj_c = raw_c.copy()

            adj_ratio = np.where((raw_c > 0) & np.isfinite(raw_c) & np.isfinite(adj_c), adj_c / raw_c, 1.0)
            # 嚴禁將缺失 Open 用當日 Close 回填！保持 NaN 以免產生日內前視偏誤
            adj_o = raw_o * adj_ratio

            df = pd.DataFrame(
                {
                    "Open": adj_o,
                    "Close": adj_c,
                    "RawOpen": raw_o,
                    "RawClose": raw_c,
                    "Volume": vol,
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


def load_or_build_clean_panels(
    universe_size: int = 120,
    period: str = "5y",
    refresh: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """載入或建立無 Open.fillna(Close) 污染、含真實原始價與還原價的乾淨面板快取"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"clean_panels_{period}_n{universe_size}.pkl"
    meta_path = CACHE_DIR / f"clean_meta_{period}_n{universe_size}.json"

    if not refresh and cache_path.exists() and meta_path.exists():
        return pd.read_pickle(cache_path), json.loads(meta_path.read_text(encoding="utf-8"))

    picker.load_dotenv_file()
    # 若為 n=120 且已有舊快取股票代號清單，優先沿用相同 120 檔以利嚴格 A/B 對照修復前後差異
    existing_5y = CACHE_DIR / "ohlcv_5y_n120.pkl"
    if universe_size == 120 and existing_5y.exists():
        old_p = pd.read_pickle(existing_5y)
        tickers = list(old_p["Close"].columns)
        if "0050.TW" not in tickers:
            tickers = ["0050.TW"] + tickers
    else:
        twse_p = pd.DataFrame(picker.fetch_json("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"))
        twse_df = pd.DataFrame({
            "Code": twse_p["Code"].astype(str).str.strip(),
            "Close": picker.to_num(twse_p["ClosingPrice"]),
            "TradeValue": picker.to_num(twse_p.get("TradeValue", pd.Series(dtype=str))) if "TradeValue" in twse_p.columns else np.nan,
            "Suffix": ".TW",
        }).drop_duplicates(subset=["Code"])
        twse_df = twse_df[twse_df["Code"].str.fullmatch(r"\d{4}", na=False)]

        tpex_df = pd.DataFrame(columns=["Code", "Close", "TradeValue", "Suffix"])
        try:
            tpex_p = pd.DataFrame(picker.fetch_json("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"))
            tv_c = picker.find_col_optional(tpex_p, ["TransactionAmount", "TradeValue"])
            tpex_df = pd.DataFrame({
                "Code": tpex_p[picker.find_col(tpex_p, ["SecuritiesCompanyCode", "Code"])].astype(str).str.strip(),
                "Close": picker.to_num(tpex_p[picker.find_col(tpex_p, ["Close", "ClosingPrice"])]),
                "TradeValue": picker.to_num(tpex_p[tv_c]) if tv_c else np.nan,
                "Suffix": ".TWO",
            }).drop_duplicates(subset=["Code"])
            tpex_df = tpex_df[tpex_df["Code"].str.fullmatch(r"\d{4}", na=False)]
        except Exception:
            pass

        all_df = pd.concat([twse_df, tpex_df], ignore_index=True)
        shares_df = picker.fetch_issued_shares_table()
        all_df = all_df.merge(shares_df, on="Code", how="left")
        all_df["MarketCap"] = all_df["Close"] * all_df["SharesIssued"].fillna(0.0)
        # 結合市值前段與成交額前段，確保涵蓋曾輝煌但市值退居二線的景氣循環／傳產股
        by_mcap = all_df.sort_values("MarketCap", ascending=False).head(int(universe_size * 0.8))
        rem = all_df[~all_df["Code"].isin(by_mcap["Code"])].sort_values("TradeValue", ascending=False).head(universe_size - len(by_mcap))
        top_df = pd.concat([by_mcap, rem], ignore_index=True).head(universe_size)
        tickers = ["0050.TW"] + [f"{r['Code']}{r['Suffix']}" for _, r in top_df.iterrows()]

    print(f"正在下載 {len(tickers)} 檔標的近 {period} 雙軌日 K（還原價＋原始價，嚴禁 Open=Close 回填）...")
    t0 = time.time()
    raw_map: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(fetch_yahoo_dual_price, tk, period, 3): tk for tk in tickers}
        for fut in as_completed(futs):
            tk = futs[fut]
            try:
                df = fut.result()
                if not df.empty:
                    raw_map[tk] = df
            except Exception:
                continue
    print(f"下載完成：成功 {len(raw_map)} / {len(tickers)} 檔（耗時 {time.time() - t0:.1f} 秒）")

    if "0050.TW" not in raw_map:
        raise RuntimeError("無法取得 0050.TW 歷史資料！")

    cal = raw_map["0050.TW"].index
    fields = ["Open", "Close", "RawOpen", "RawClose", "Volume"]
    aligned = {f: {} for f in fields}
    for tk, df in raw_map.items():
        if len(df) < 150:
            continue
        for f in fields:
            aligned[f][tk] = df[f]

    panels = {}
    # Close / RawClose 僅允許最多 3 日停牌前值延續（持倉估值用）；Open / RawOpen / Volume 絕不 ffill，確保停牌日無法偷成交！
    panels["Close"] = pd.DataFrame(aligned["Close"]).reindex(cal).ffill(limit=3)
    panels["RawClose"] = pd.DataFrame(aligned["RawClose"]).reindex(cal).ffill(limit=3)
    panels["Open"] = pd.DataFrame(aligned["Open"]).reindex(cal)
    panels["RawOpen"] = pd.DataFrame(aligned["RawOpen"]).reindex(cal)
    panels["Volume"] = pd.DataFrame(aligned["Volume"]).reindex(cal).fillna(0.0)
    # 歷史真實新台幣成交額 = 原始未除息股價 × 股數
    panels["Turnover"] = panels["RawClose"] * panels["Volume"]
    # 自動修復 Yahoo Finance 未回溯調整之停牌分割／減資斷層（不更動 RawClose/RawOpen）
    panels, split_fixes = sanitize_corporate_action_splits(panels)

    meta = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "period": period,
        "universe_requested": universe_size,
        "universe_loaded": int(panels["Close"].shape[1] - 1),
        "start_date": cal[0].strftime("%Y-%m-%d"),
        "end_date": cal[-1].strftime("%Y-%m-%d"),
        "split_fixes_count": len(split_fixes),
    }
    pd.to_pickle(panels, cache_path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return panels, meta


def compute_rolling_r2_60(log_close_df: pd.DataFrame) -> pd.DataFrame:
    window = 60
    x = np.arange(window, dtype=float)
    x_c = x - x.mean()
    ss_x = float(np.sum(x_c ** 2))
    arr = log_close_df.to_numpy(dtype=float)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=float)
    for i in range(window - 1, n_rows):
        sub = arr[i - window + 1 : i + 1, :]
        valid = np.all(np.isfinite(sub), axis=0)
        if not np.any(valid):
            continue
        y = sub[:, valid]
        y_c = y - np.mean(y, axis=0)
        ss_y = np.sum(y_c ** 2, axis=0)
        cov_xy = x_c @ y_c
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.where((ss_y > 1e-12) & (cov_xy > 0), (cov_xy ** 2) / (ss_x * ss_y), 0.0)
        out[i, valid] = np.clip(r2, 0.0, 1.0)
    return pd.DataFrame(out, index=log_close_df.index, columns=log_close_df.columns)


def fetch_or_load_monthly_revenue(
    tickers: list[str], cal: pd.DatetimeIndex, refresh: bool = False
) -> pd.DataFrame:
    """下載（或增量補齊）FinMind 歷史月營收，並以嚴格「次月 12 日收盤可見」轉換為日頻 RevSustained 矩陣。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw_store_path = CACHE_DIR / "finmind_month_rev_raw_dict.pkl"
    raw_dict: dict[str, list[dict]] = {}
    if not refresh and raw_store_path.exists():
        try:
            with open(raw_store_path, "rb") as f:
                raw_dict = pickle.load(f)
        except Exception:
            raw_dict = {}

    picker.load_dotenv_file()
    token = os.environ.get("FINMIND_TOKEN", "").strip()
    code_to_tks: dict[str, list[str]] = {}
    for tk in tickers:
        if tk != "0050.TW":
            code_to_tks.setdefault(tk.split(".")[0], []).append(tk)

    missing_codes = [c for c in code_to_tks if c not in raw_dict]
    if missing_codes and token:
        headers = {"Authorization": f"Bearer {token}"}

        def _fetch_one(code: str) -> tuple[str, list[dict] | None]:
            params = {"dataset": "TaiwanStockMonthRevenue", "data_id": code, "start_date": "2015-01-01"}
            for att in range(3):
                try:
                    r = FM_SESSION.get(picker.FINMIND_API_URL, headers=headers, params=params, timeout=20)
                    if r.status_code == 200:
                        j = r.json()
                        if j.get("msg") == "success":
                            return code, j.get("data") or []
                    elif r.status_code == 402:
                        return code, None
                except Exception:
                    pass
                time.sleep(0.4 * (att + 1))
            return code, []

        with ThreadPoolExecutor(max_workers=6) as pool:
            for fut in as_completed([pool.submit(_fetch_one, c) for c in missing_codes]):
                c, rows = fut.result()
                if rows is not None:
                    raw_dict[c] = rows
        with open(raw_store_path, "wb") as f:
            pickle.dump(raw_dict, f)

    rev_panel = pd.DataFrame(np.nan, index=cal, columns=tickers, dtype=float)
    for code, tk_list in code_to_tks.items():
        rows = raw_dict.get(code)
        if not rows:
            continue
        ym_rev: dict[tuple[int, int], float] = {}
        ym_avail: dict[tuple[int, int], pd.Timestamp] = {}
        for r in rows:
            try:
                y, m, val = int(r["revenue_year"]), int(r["revenue_month"]), float(r["revenue"])
            except Exception:
                continue
            if not (1 <= m <= 12 and val >= 0):
                continue
            ym_rev[(y, m)] = val
            ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
            statutory_dt = pd.Timestamp(year=ny, month=nm, day=12)
            ct_raw = str(r.get("create_time") or "").strip()
            if len(ct_raw) >= 10:
                try:
                    ct_dt = pd.Timestamp(ct_raw[:10])
                    if statutory_dt < ct_dt <= (statutory_dt + pd.Timedelta(days=20)):
                        statutory_dt = ct_dt
                except Exception:
                    pass
            ym_avail[(y, m)] = statutory_dt

        events: list[tuple[pd.Timestamp, float]] = []
        for (y, m), cur_v in sorted(ym_rev.items()):
            prev_v = ym_rev.get((y - 1, m))
            if prev_v is None or prev_v <= 0:
                continue
            rev_yoy = (cur_v / prev_v - 1.0) * 100.0
            cur_ytd = [ym_rev.get((y, k)) for k in range(1, m + 1)]
            prev_ytd = [ym_rev.get((y - 1, k)) for k in range(1, m + 1)]
            if all(v is not None for v in cur_ytd) and all(v is not None for v in prev_ytd) and sum(prev_ytd) > 0:
                sustained = 0.60 * rev_yoy + 0.40 * ((sum(cur_ytd) / sum(prev_ytd) - 1.0) * 100.0)
            else:
                sustained = rev_yoy
            events.append((ym_avail[(y, m)], float(sustained)))

        if not events:
            continue
        ev_df = pd.DataFrame(events, columns=["dt", "val"]).drop_duplicates(subset=["dt"], keep="last").set_index("dt").sort_index()
        union_idx = cal.union(ev_df.index).sort_values()
        s_aligned = ev_df["val"].reindex(union_idx).ffill(limit=45).reindex(cal)
        for tk in tk_list:
            rev_panel[tk] = s_aligned
    return rev_panel


def precompute_ledger_indicators(
    panels: dict[str, pd.DataFrame],
    extra_factors: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """預計算所有技術指標與（選用）基本面／籌碼對齊矩陣"""
    close_df = panels["Close"]
    val_df = panels["Turnover"]
    ret_df = close_df.pct_change()
    ma20 = close_df.rolling(20).mean()
    ma60 = close_df.rolling(60).mean()
    ma120 = close_df.rolling(120).mean()
    avg_val_20 = val_df.rolling(20).mean()
    avg_val_60 = val_df.rolling(60).mean()
    bias60 = close_df / ma60 - 1.0

    mom60 = close_df / close_df.shift(60) - 1.0
    mom120 = close_df / close_df.shift(120) - 1.0
    comp_mom = 0.50 * mom60 + 0.50 * mom120

    c_skip5 = close_df.shift(5)
    comp_mom_skip5 = 0.50 * (c_skip5 / close_df.shift(65) - 1.0) + 0.50 * (c_skip5 / close_df.shift(125) - 1.0)
    r2_60 = compute_rolling_r2_60(np.log(close_df.where(close_df > 0)))

    out = {
        "ret": ret_df,
        "ma20": ma20,
        "ma60": ma60,
        "ma120": ma120,
        "avg_val_20": avg_val_20,
        "avg_val_60": avg_val_60,
        "bias60": bias60,
        "comp_mom": comp_mom,
        "comp_mom_skip5": comp_mom_skip5,
        "r2_60": r2_60,
    }
    if extra_factors:
        out.update(extra_factors)
    return out


def determine_regime_scale(
    p0: float,
    ma20_0: float,
    ma60_0: float,
    ma120_0: float,
    prev_scale: float | None,
    hyst_pct: float = 0.0,
) -> float:
    if hyst_pct <= 0.0 or prev_scale is None:
        if p0 >= ma60_0:
            return 1.0
        if (p0 >= ma120_0) or (p0 >= ma20_0):
            return 0.5
        return 0.0
    up, dn = 1.0 + hyst_pct, 1.0 - hyst_pct
    if prev_scale == 1.0:
        if p0 >= ma60_0 * dn:
            return 1.0
        if (p0 >= ma120_0 * dn) or (p0 >= ma20_0 * dn):
            return 0.5
        return 0.0
    if prev_scale == 0.5:
        if p0 >= ma60_0 * up:
            return 1.0
        if (p0 >= ma120_0 * dn) or (p0 >= ma20_0 * dn):
            return 0.5
        return 0.0
    if p0 >= ma60_0 * up:
        return 1.0
    if (p0 >= ma120_0 * up) or (p0 >= ma20_0 * up):
        return 0.5
    return 0.0


def build_event_dates(dates: pd.DatetimeIndex, start_idx: int, rebal_day: int = 15) -> tuple[set[int], set[int]]:
    monthly_rebal: set[int] = set()
    weekly_check: set[int] = set()
    seen_ym: set[tuple[int, int]] = set()
    for idx in range(start_idx, len(dates)):
        dt = dates[idx]
        ym = (dt.year, dt.month)
        if dt.day >= rebal_day and ym not in seen_ym:
            monthly_rebal.add(idx)
            seen_ym.add(ym)
        if idx == len(dates) - 1 or dates[idx + 1].isocalendar().week != dt.isocalendar().week:
            weekly_check.add(idx)
    monthly_rebal.add(start_idx)
    return monthly_rebal, weekly_check


def compute_ledger_metrics(
    name: str,
    label_zh: str,
    eq_series: pd.Series,
    total_fee_twd: float,
    trade_count: int,
    avg_exposure_pct: float,
    rf_annual: float = RF_ANNUAL,
) -> dict:
    daily_ret = eq_series.pct_change().dropna()
    n_days = len(eq_series)
    years = max(0.05, (eq_series.index[-1] - eq_series.index[0]).days / 365.25)
    init_v = float(eq_series.iloc[0]) if float(eq_series.iloc[0]) > 0 else INITIAL_CAPITAL
    # 以 INITIAL_CAPITAL 為基準計算總報酬（第 0 天可能含建倉成本）
    total_ret_pct = (float(eq_series.iloc[-1]) / INITIAL_CAPITAL - 1.0) * 100.0
    cagr_pct = ((float(eq_series.iloc[-1]) / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0

    peaks = eq_series.cummax()
    dd_series = (eq_series / peaks - 1.0) * 100.0
    mdd_pct = float(dd_series.min())

    ann_vol_pct = float(daily_ret.std() * np.sqrt(252) * 100.0) if len(daily_ret) > 2 else 0.0
    rf_daily = rf_annual / 252.0
    if len(daily_ret) > 2 and daily_ret.std() > 0:
        sharpe = (float((daily_ret - rf_daily).mean()) * 252.0) / (float(daily_ret.std()) * np.sqrt(252.0))
    else:
        sharpe = 0.0
    calmar = cagr_pct / abs(mdd_pct) if mdd_pct < -0.01 else 0.0
    # 累計摩擦佔初始本金／平均資產之年化與累計參考：此處同時提供總扣費佔平均資產累計損耗（%）
    return {
        "name": name,
        "label_zh": label_zh,
        "years": round(years, 2),
        "days": n_days,
        "final_value_twd": round(float(eq_series.iloc[-1]), 0),
        "total_return_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "mdd_pct": round(mdd_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "avg_exposure_pct": round(avg_exposure_pct, 1),
        "trade_count": int(trade_count),
        "total_fee_drag_pct": round(total_fee_twd * 100.0, 2),
        "equity_series": eq_series,
        "drawdown_series": dd_series,
    }


def simulate_ledger_variant(
    cfg: LedgerConfig,
    panels: dict[str, pd.DataFrame],
    ind: dict,
    start_idx: int = 130,
    end_idx: int | None = None,
    rebal_day: int = 15,
) -> dict:
    """零失真零股帳本回測核心：追蹤真實 cash 與各股還原單位數 units[tk]（價值自然漂移、無每日免費再平衡）"""
    close_df = panels["Close"]
    open_df = panels["Open"]
    raw_close_df = panels["RawClose"]
    raw_open_df = panels["RawOpen"]
    vol_df = panels["Volume"]

    n_total = len(close_df.index)
    stop_idx = min(n_total, end_idx) if end_idx is not None else n_total
    dates = close_df.index
    sat_cols = [c for c in close_df.columns if c != "0050.TW"]

    if cfg.buy_and_hold_0050:
        # 基準 0050 同樣於 start_idx+1 開盤（若 next_open_exec）以含滑價與手續費買進持有，做到完全公平對齊
        exec_i = min(start_idx + 1, stop_idx - 1) if cfg.next_open_exec else start_idx
        o0 = open_df["0050.TW"].iloc[exec_i] if cfg.next_open_exec else close_df["0050.TW"].iloc[exec_i]
        if not (np.isfinite(o0) and o0 > 0):
            o0 = close_df["0050.TW"].iloc[exec_i]
        buy_px = float(o0) * (1.0 + (cfg.slippage_one_way if cfg.next_open_exec else 0.0))
        fee = max(MIN_FEE_TWD, INITIAL_CAPITAL * BUY_FEE)
        units0 = (INITIAL_CAPITAL - fee) / buy_px
        eq_vals = np.full(stop_idx - start_idx, INITIAL_CAPITAL, dtype=float)
        for i in range(exec_i, stop_idx):
            eq_vals[i - start_idx] = units0 * float(close_df["0050.TW"].iloc[i])
        eq_s = pd.Series(eq_vals, index=dates[start_idx:stop_idx], name=cfg.name)
        drag = (fee / INITIAL_CAPITAL) + (cfg.slippage_one_way if cfg.next_open_exec else 0.0)
        return compute_ledger_metrics(cfg.name, cfg.label_zh, eq_s, drag, 1, 100.0)

    monthly_rebal, weekly_check = build_event_dates(dates[:stop_idx], start_idx, rebal_day=rebal_day)

    ret_df = ind["ret"]
    ma20 = ind["ma20"]
    ma60 = ind["ma60"]
    ma120 = ind["ma120"]
    avg_val_20 = ind["avg_val_20"]
    avg_val_60 = ind["avg_val_60"]
    bias60 = ind["bias60"]
    mom_mat = ind["comp_mom_skip5"] if cfg.skip_recent_days > 0 else ind["comp_mom"]
    r2_mat = ind["r2_60"]
    rev_mat = ind.get("rev_sustained")    # 已做次月 11 日延遲對齊之持續營收成長矩陣
    trust_mat = ind.get("it_ratio_5d")    # 近 5 日投信買超佔成交額比矩陣
    margin_mat = ind.get("margin_10d_pct")

    cash = INITIAL_CAPITAL
    # positions[tk] = {"units": 還原股價對應單位數, "entry_adj_px": 進場還原價}
    positions: dict[str, dict[str, float]] = {}
    prev_scale: float | None = None
    total_fee_ratio_sum = 0.0
    trade_count = 0
    exposure_sum = 0.0
    equity_vals = np.full(stop_idx - start_idx, np.nan, dtype=float)

    pending_rebal_targets: dict[str, float] | None = None   # tk -> target weight of total equity
    pending_new_scale: float | None = None
    pending_stops: set[str] = set()

    def pick_satellites(day_idx: int, target_n: int, current_held: set[str]) -> list[str]:
        if target_n <= 0:
            return []
        c_row = close_df.iloc[day_idx]
        rc_row = raw_close_df.iloc[day_idx]
        m20_row = ma20.iloc[day_idx]
        m60_row = ma60.iloc[day_idx]
        b60_row = bias60.iloc[day_idx]
        val20_row = avg_val_20.iloc[day_idx]
        val60_row = avg_val_60.iloc[day_idx]
        mom_row = mom_mat.iloc[day_idx]
        r2_row = r2_mat.iloc[day_idx]
        rev_row = rev_mat.iloc[day_idx] if rev_mat is not None else None
        tr_row = trust_mat.iloc[day_idx] if trust_mat is not None else None
        mg_row = margin_mat.iloc[day_idx] if margin_mat is not None else None

        # 動態時點入池（Point-in-Time Liquidity Top-K）：僅允許當下過去 60 日均成交額前 K 大進入候選池
        if cfg.dynamic_top_k > 0:
            v60_valid = val60_row[sat_cols].dropna()
            pit_pool = set(v60_valid.nlargest(cfg.dynamic_top_k).index)
        else:
            pit_pool = set(sat_cols)

        elig = []
        for tk in sat_cols:
            if tk not in pit_pool:
                continue
            px = c_row[tk]
            raw_px = rc_row[tk]
            check_px = raw_px if (np.isfinite(raw_px) and raw_px > 0) else px
            if not (np.isfinite(px) and np.isfinite(check_px) and 15.0 <= check_px <= 2500.0):
                continue
            v20 = val20_row[tk]
            if not (np.isfinite(v20) and v20 >= MIN_AVG_VAL_20):
                continue
            if not (np.isfinite(m20_row[tk]) and np.isfinite(m60_row[tk]) and px > m20_row[tk] and px > m60_row[tk]):
                continue
            b60 = b60_row[tk]
            if not (np.isfinite(b60) and b60 <= MAX_BIAS_60):
                continue
            mv = mom_row[tk]
            if not np.isfinite(mv):
                continue

            # 若啟用月營收成長因子且當日已有營收資料：比照實盤要求 RevSustained > 0
            rv = np.nan
            if cfg.w_rev > 0 and rev_row is not None:
                rv = rev_row.get(tk, np.nan)
                if pd.notna(rv) and float(rv) <= 0.0:
                    continue

            tv = tr_row.get(tk, np.nan) if (tr_row is not None) else np.nan

            # 若啟用融資過熱濾網（無投信買超且 10 日融資暴增 > 門檻則剔除）
            if cfg.use_margin_filter and mg_row is not None:
                mg_v = mg_row.get(tk, np.nan)
                t_val = float(tv) if pd.notna(tv) else 0.0
                if t_val <= 0.0 and pd.notna(mg_v) and float(mg_v) > cfg.max_margin_10d_pct:
                    continue

            r2v = float(r2_row[tk]) if np.isfinite(r2_row[tk]) else 0.5
            elig.append((tk, float(mv), r2v, float(rv) if pd.notna(rv) else np.nan, float(tv) if pd.notna(tv) else np.nan))

        if not elig:
            return []

        df_e = pd.DataFrame(elig, columns=["tk", "mom", "r2", "rev", "trust"])
        df_e["r_mom_raw"] = df_e["mom"].rank(pct=True)
        if cfg.r2_weight > 0:
            df_e["r_r2"] = df_e["r2"].rank(pct=True)
            df_e["r_mom"] = (1.0 - cfg.r2_weight) * df_e["r_mom_raw"] + cfg.r2_weight * df_e["r_r2"]
        else:
            df_e["r_mom"] = df_e["r_mom_raw"]

        # 動態有效權重正規化（若早期年份無籌碼或個別標的缺營收，以中位數 0.5 補齊，不產生前視）
        has_rev = cfg.w_rev > 0 and df_e["rev"].notna().sum() >= 3
        has_tr = cfg.w_trust > 0 and df_e["trust"].notna().sum() >= 3

        w_m = cfg.w_mom
        w_r = cfg.w_rev if has_rev else 0.0
        w_t = cfg.w_trust if has_tr else 0.0
        w_sum = max(1e-9, w_m + w_r + w_t)

        score = (w_m / w_sum) * df_e["r_mom"]
        if has_rev:
            score = score + (w_r / w_sum) * df_e["rev"].rank(pct=True).fillna(0.5)
        if has_tr:
            score = score + (w_t / w_sum) * df_e["trust"].rank(pct=True).fillna(0.5)

        df_e["score"] = score
        df_e = df_e.sort_values("score", ascending=False).reset_index(drop=True)

        ret_slice = ret_df.iloc[max(0, day_idx - 59) : day_idx + 1]

        def too_corr(cand: str, chosen: list[str]) -> bool:
            if not chosen:
                return False
            s1 = ret_slice[cand].dropna()
            for ch in chosen:
                s2 = ret_slice[ch].dropna()
                aligned = pd.concat([s1, s2], axis=1).dropna()
                if len(aligned) >= 20:
                    cv = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                    if np.isfinite(cv) and cv > MAX_PAIR_CORR:
                        return True
            return False

        chosen: list[str] = []
        if cfg.rank_buffer_n > target_n and current_held:
            for tk in df_e.head(cfg.rank_buffer_n)["tk"]:
                if len(chosen) >= target_n:
                    break
                if tk in current_held and not too_corr(tk, chosen):
                    chosen.append(tk)
        for tk in df_e["tk"]:
            if len(chosen) >= target_n:
                break
            if tk in chosen:
                continue
            if not too_corr(tk, chosen):
                chosen.append(tk)
        return chosen

    def execute_orders_at(
        day_idx: int,
        target_weights: dict[str, float],
        use_open: bool,
    ) -> dict[str, float]:
        """以真實現金＋零股單位帳本執行換股；若某檔當日停牌無有效開盤價，保留為待執行清單順延至次日"""
        nonlocal cash, trade_count, total_fee_ratio_sum
        px_row = open_df.iloc[day_idx] if use_open else close_df.iloc[day_idx]
        raw_px_row = raw_open_df.iloc[day_idx] if use_open else raw_close_df.iloc[day_idx]
        c_fallback = close_df.iloc[max(0, day_idx - 1)]
        vol_row = vol_df.iloc[day_idx]
        slip = cfg.slippage_one_way if use_open else 0.0

        # 計算當下換股前總資產市值
        port_val = cash
        for tk, pos in positions.items():
            p_mark = px_row[tk] if (np.isfinite(px_row[tk]) and px_row[tk] > 0) else c_fallback[tk]
            port_val += pos["units"] * float(p_mark)
        if port_val <= 0:
            return {}

        min_delta_twd = cfg.rebal_min_band_pct * port_val
        deferred: dict[str, float] = {}

        # 第一步：先執行所有「清倉與減碼賣出」釋放真實現金（避免先買後賣超支現金）
        for tk in list(positions.keys()):
            tgt_w = target_weights.get(tk, 0.0)
            adj_p = px_row[tk]
            can_trade = np.isfinite(adj_p) and adj_p > 0 and (tk == "0050.TW" or vol_row[tk] > 0)
            if not can_trade:
                # 停牌無法賣出：維持原部位並排入次日繼續嘗試
                if tgt_w == 0.0:
                    deferred[tk] = 0.0
                continue

            curr_val = positions[tk]["units"] * float(adj_p)
            tgt_val = tgt_w * port_val
            tax = ETF_TAX if tk == "0050.TW" else STOCK_TAX

            if tgt_w <= 1e-9:
                # 全數清倉賣出
                sell_adj_p = float(adj_p) * (1.0 - slip)
                gross = positions[tk]["units"] * sell_adj_p
                fee = max(MIN_FEE_TWD, gross * SELL_FEE)
                t_cost = gross * tax
                net = max(0.0, gross - fee - t_cost)
                cash += net
                positions.pop(tk, None)
                trade_count += 1
                total_fee_ratio_sum += (fee + t_cost + positions.get(tk, {}).get("units", 0.0) * 0.0 + (curr_val - gross)) / port_val
            elif (curr_val - tgt_val) >= min_delta_twd:
                # 超過 3% 免微調門檻才執行減碼賣出
                sell_val_target = curr_val - tgt_val
                raw_p = raw_px_row[tk]
                if cfg.quantize_odd_lot and np.isfinite(raw_p) and raw_p > 0:
                    raw_shares_sell = int(sell_val_target // float(raw_p))
                    if raw_shares_sell <= 0:
                        continue
                    sell_frac = min(1.0, (raw_shares_sell * float(raw_p)) / curr_val)
                else:
                    sell_frac = min(1.0, sell_val_target / curr_val)

                units_sell = positions[tk]["units"] * sell_frac
                sell_adj_p = float(adj_p) * (1.0 - slip)
                gross = units_sell * sell_adj_p
                fee = max(MIN_FEE_TWD, gross * SELL_FEE)
                t_cost = gross * tax
                cash += max(0.0, gross - fee - t_cost)
                positions[tk]["units"] -= units_sell
                if positions[tk]["units"] <= 1e-9:
                    positions.pop(tk, None)
                trade_count += 1
                total_fee_ratio_sum += (fee + t_cost + (units_sell * float(adj_p) - gross)) / port_val

        # 第二步：執行所有「新進與加碼買進」（嚴格受限於帳上可用 cash）
        buy_orders: list[tuple[str, float]] = []
        for tk, tgt_w in target_weights.items():
            if tgt_w <= 1e-9:
                continue
            adj_p = px_row[tk]
            can_trade = np.isfinite(adj_p) and adj_p > 0 and (tk == "0050.TW" or vol_row[tk] > 0)
            if not can_trade:
                deferred[tk] = tgt_w
                continue
            curr_val = positions[tk]["units"] * float(adj_p) if tk in positions else 0.0
            tgt_val = tgt_w * port_val
            need_val = tgt_val - curr_val
            # 新進部位不受 3% 免微調門檻阻擋；續抱部位差額 < 3% 免動省稅費
            if (tk not in positions and need_val > 500.0) or (tk in positions and need_val >= min_delta_twd):
                buy_orders.append((tk, need_val))

        total_need = sum(v for _, v in buy_orders)
        # 若現金因續抱部位市值漂移膨脹而略小於目標買額，按可用現金等比縮放，絕不透支槓桿
        avail_scale = min(1.0, (cash * 0.999) / total_need) if total_need > 0 else 0.0

        for tk, raw_need in buy_orders:
            budget = raw_need * avail_scale
            if budget < 500.0 or cash < 500.0:
                continue
            adj_p = float(px_row[tk])
            buy_adj_p = adj_p * (1.0 + slip)
            raw_p = raw_px_row[tk]

            if cfg.quantize_odd_lot and np.isfinite(raw_p) and raw_p > 0:
                buy_raw_p = float(raw_p) * (1.0 + slip)
                est_fee = max(MIN_FEE_TWD, budget * BUY_FEE)
                n_shares = int(max(0.0, budget - est_fee) // buy_raw_p)
                if n_shares <= 0:
                    continue
                gross_spend = n_shares * buy_raw_p
                fee = max(MIN_FEE_TWD, gross_spend * BUY_FEE)
                while n_shares > 0 and (gross_spend + fee) > cash:
                    n_shares -= 1
                    gross_spend = n_shares * buy_raw_p
                    fee = max(MIN_FEE_TWD, gross_spend * BUY_FEE)
                if n_shares <= 0:
                    continue
                units_add = gross_spend / buy_adj_p
            else:
                fee = max(MIN_FEE_TWD, budget * BUY_FEE)
                gross_spend = min(cash - fee, budget - fee)
                if gross_spend <= 0:
                    continue
                units_add = gross_spend / buy_adj_p

            cash -= (gross_spend + fee)
            slip_cost = units_add * (buy_adj_p - adj_p)
            total_fee_ratio_sum += (fee + slip_cost) / port_val
            trade_count += 1

            if tk in positions:
                positions[tk]["units"] += units_add
            else:
                positions[tk] = {"units": units_add, "entry_adj_px": buy_adj_p}

        return deferred

    for idx in range(start_idx, stop_idx):
        # 1) 開盤優先執行「昨日收盤觸發之 20% 災難停損」與「昨日收盤排定之換股目標」
        if cfg.next_open_exec:
            if pending_stops:
                px_o = open_df.iloc[idx]
                vol_o = vol_df.iloc[idx]
                c_prev = close_df.iloc[max(0, idx - 1)]
                port_mark = cash + sum(
                    p["units"] * float(px_o[t] if (np.isfinite(px_o[t]) and px_o[t] > 0) else c_prev[t])
                    for t, p in positions.items()
                )
                still_stopping: set[str] = set()
                for tk in pending_stops:
                    if tk not in positions:
                        continue
                    adj_o = px_o[tk]
                    if not (np.isfinite(adj_o) and adj_o > 0 and vol_o[tk] > 0):
                        still_stopping.add(tk)
                        continue
                    pos = positions.pop(tk)
                    sell_p = float(adj_o) * (1.0 - cfg.slippage_one_way)
                    gross = pos["units"] * sell_p
                    fee = max(MIN_FEE_TWD, gross * SELL_FEE)
                    tax = gross * STOCK_TAX
                    cash += max(0.0, gross - fee - tax)
                    trade_count += 1
                    if port_mark > 0:
                        total_fee_ratio_sum += (fee + tax + pos["units"] * (float(adj_o) - sell_p)) / port_mark
                pending_stops = still_stopping

            if pending_rebal_targets is not None:
                # 若待買清單中有剛被停損的股票則自動排除
                clean_targets = {k: v for k, v in pending_rebal_targets.items() if k not in pending_stops}
                deferred = execute_orders_at(idx, clean_targets, use_open=True)
                if pending_new_scale is not None:
                    prev_scale = pending_new_scale
                    pending_new_scale = None
                pending_rebal_targets = clean_targets if deferred else None

        # 2) 收盤按當日真實還原收盤價計算總資產淨值與實際曝險比例
        c_today = close_df.iloc[idx]
        pos_mkt_val = 0.0
        for tk, pos in positions.items():
            px = c_today[tk]
            if np.isfinite(px) and px > 0:
                pos_mkt_val += pos["units"] * float(px)
        total_eq = cash + pos_mkt_val
        equity_vals[idx - start_idx] = total_eq
        if total_eq > 0:
            exposure_sum += (pos_mkt_val / total_eq) * 100.0

        # 3) 收盤檢查 20% 災難底線（next_open_exec=True 時排入明日開盤出場；否則同日收盤出場供舊版對照）
        for tk, pos in list(positions.items()):
            if tk == "0050.TW":
                continue
            px = c_today[tk]
            if np.isfinite(px) and px <= pos["entry_adj_px"] * (1.0 - DISASTER_SL_PCT):
                if cfg.next_open_exec:
                    pending_stops.add(tk)
                else:
                    gross = pos["units"] * float(px)
                    fee = max(MIN_FEE_TWD, gross * SELL_FEE)
                    tax = gross * STOCK_TAX
                    cash += max(0.0, gross - fee - tax)
                    positions.pop(tk, None)
                    trade_count += 1
                    if total_eq > 0:
                        total_fee_ratio_sum += (fee + tax) / total_eq
                    equity_vals[idx - start_idx] = cash + sum(
                        p["units"] * float(c_today[t]) for t, p in positions.items() if np.isfinite(c_today[t])
                    )

        # 4) 收盤後依月頻換股日或週頻主開關巡檢日產生下一交易日目標部位
        is_monthly = idx in monthly_rebal
        is_weekly = idx in weekly_check
        if not (is_monthly or is_weekly):
            continue

        p0 = float(c_today["0050.TW"])
        m20_0 = float(ma20.iloc[idx]["0050.TW"])
        m60_0 = float(ma60.iloc[idx]["0050.TW"])
        m120_0 = float(ma120.iloc[idx]["0050.TW"])
        if not (np.isfinite(p0) and np.isfinite(m20_0) and np.isfinite(m60_0) and np.isfinite(m120_0)):
            continue
        new_scale = determine_regime_scale(p0, m20_0, m60_0, m120_0, prev_scale, cfg.switch_hyst_pct)

        regime_changed = (prev_scale is None) or (new_scale != prev_scale)
        if not is_monthly and not regime_changed:
            continue

        target_sat_n = cfg.top_n if new_scale == 1.0 else (max(1, cfg.top_n // 2) if new_scale == 0.5 else 0)
        new_weights: dict[str, float] = {}
        if new_scale > 0.0:
            new_weights["0050.TW"] = 0.50 * new_scale
            curr_sat_held = {tk for tk in positions if tk != "0050.TW" and tk not in pending_stops}
            chosen_sats = pick_satellites(idx, target_sat_n, curr_sat_held)
            unit_w = 0.50 / cfg.top_n
            for tk in chosen_sats:
                new_weights[tk] = unit_w

        if cfg.next_open_exec:
            if idx < stop_idx - 1:
                pending_rebal_targets = new_weights
                pending_new_scale = new_scale
        else:
            execute_orders_at(idx, new_weights, use_open=False)
            prev_scale = new_scale
            pos_v_after = sum(p["units"] * float(c_today[t]) for t, p in positions.items() if np.isfinite(c_today[t]))
            equity_vals[idx - start_idx] = cash + pos_v_after

    eq_series = pd.Series(equity_vals, index=dates[start_idx:stop_idx], name=cfg.name)
    avg_exp = exposure_sum / max(1, (stop_idx - start_idx))
    return compute_ledger_metrics(cfg.name, cfg.label_zh, eq_series, total_fee_ratio_sum, trade_count, avg_exp)


def evaluate_tranched_variant(
    cfg: LedgerConfig,
    panels: dict[str, pd.DataFrame],
    ind: dict,
    start_idx: int = 130,
    end_idx: int | None = None,
    rebal_days: list[int] | None = None,
) -> dict:
    """跨每月 6 個換股日（1/5/10/15/20/25）執行交錯評估，回傳多日均值、標準差、最差值與合成等權淨值曲線"""
    days = rebal_days or (TRANCHE_DAYS if not cfg.buy_and_hold_0050 else [15])
    runs = [simulate_ledger_variant(cfg, panels, ind, start_idx=start_idx, end_idx=end_idx, rebal_day=d) for d in days]
    cagrs = [r["cagr_pct"] for r in runs]
    sharpes = [r["sharpe"] for r in runs]
    mdds = [r["mdd_pct"] for r in runs]
    calmars = [r["calmar"] for r in runs]
    trades = [r["trade_count"] for r in runs]
    drags = [r["total_fee_drag_pct"] for r in runs]
    exps = [r["avg_exposure_pct"] for r in runs]
    tot_rets = [r["total_return_pct"] for r in runs]
    finals = [r["final_value_twd"] for r in runs]

    eq_concat = pd.concat([r["equity_series"] for r in runs], axis=1)
    mean_eq = eq_concat.mean(axis=1)
    mean_eq.name = cfg.name
    mean_dd = (mean_eq / mean_eq.cummax() - 1.0) * 100.0

    return {
        "name": cfg.name,
        "label_zh": cfg.label_zh,
        "tranche_days": days,
        "years": runs[0]["years"],
        "days": runs[0]["days"],
        "cagr_mean": round(float(np.mean(cagrs)), 2),
        "cagr_std": round(float(np.std(cagrs)), 2),
        "cagr_min": round(float(np.min(cagrs)), 2),
        "cagr_max": round(float(np.max(cagrs)), 2),
        "cagr_list": cagrs,
        "total_return_mean": round(float(np.mean(tot_rets)), 2),
        "final_value_mean": round(float(np.mean(finals)), 0),
        "mdd_mean": round(float(np.mean(mdds)), 2),
        "mdd_worst": round(float(np.min(mdds)), 2),
        "sharpe_mean": round(float(np.mean(sharpes)), 2),
        "sharpe_min": round(float(np.min(sharpes)), 2),
        "calmar_mean": round(float(np.mean(calmars)), 2),
        "avg_exposure_pct": round(float(np.mean(exps)), 1),
        "trade_count_mean": round(float(np.mean(trades)), 1),
        "fee_drag_mean_pct": round(float(np.mean(drags)), 2),
        "equity_series": mean_eq,
        "drawdown_series": mean_dd,
    }


def main():
    panels, meta = load_or_build_clean_panels(universe_size=120, period="5y", refresh=False)
    ind = precompute_ledger_indicators(panels)
    start_idx = 130
    bt_start = panels["Close"].index[start_idx].strftime("%Y-%m-%d")
    bt_end = panels["Close"].index[-1].strftime("%Y-%m-%d")

    print(f"\n================ Step 1：零失真零股帳本引擎 A/B 對照審計（{bt_start} ～ {bt_end}）================")
    print("（已修復：1.股數漂移無免費日再平衡 2.T+1開盤+0.20%滑價+零股取整+3%免微調 3.停損隔日開盤出場 4.無Open=Close前視 5.Sharpe扣1.5%無風險利率）\n")

    variants = [
        LedgerConfig("0050_BuyHold", "0050 買進持有基準", buy_and_hold_0050=True),
        LedgerConfig("v4.0_Base", "無換股緩衝 + 無 R²", top_n=4, rank_buffer_n=4, r2_weight=0.0),
        LedgerConfig("v4.2_RankBuf8", "前 8 緩衝 + 無 R²", top_n=4, rank_buffer_n=8, r2_weight=0.0),
        LedgerConfig("v4.3_RB8_R2_25", "現行 v4.3（前 8 緩衝 + R² 25%）", top_n=4, rank_buffer_n=8, r2_weight=0.25),
        LedgerConfig("v4.4_RB10_R2_25", "候選微調（前 10 緩衝 + R² 25%）", top_n=4, rank_buffer_n=10, r2_weight=0.25),
    ]

    rows = []
    for cfg in variants:
        tr = evaluate_tranched_variant(cfg, panels, ind, start_idx=start_idx)
        rows.append({k: v for k, v in tr.items() if k not in ("equity_series", "drawdown_series")})
        print(
            f"  {tr['name']:<16} | 6日均 CAGR {tr['cagr_mean']:5.2f}% ± {tr['cagr_std']:4.2f}% "
            f"(最差 {tr['cagr_min']:5.2f}%) | 均 Sharpe(扣1.5%) {tr['sharpe_mean']:.2f} (最差 {tr['sharpe_min']:.2f}) "
            f"| 均 MDD {tr['mdd_mean']:6.2f}% (最差 {tr['mdd_worst']:6.2f}%) | 均交易 {tr['trade_count_mean']:5.1f}次 / 摩擦 {tr['fee_drag_mean_pct']:5.2f}%"
        )

    out_report = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "engine": "v5.0_ZeroDistortion_OddLot_Ledger",
        "period": f"{bt_start} ~ {bt_end}",
        "assumptions": {
            "execution": "T+1 Open",
            "slippage_one_way_pct": DEFAULT_SLIPPAGE * 100,
            "rf_annual_pct": RF_ANNUAL * 100,
            "rebal_min_band_pct": REBAL_MIN_BAND_PCT * 100,
            "odd_lot_quantization": True,
            "stop_loss_20pct_exec": "T+1 Open",
            "tranche_days": TRANCHE_DAYS,
        },
        "tranched_results_5y_n120": rows,
    }
    out_path = BASE_DIR / "robustness_audit_report.json"
    out_path.write_text(json.dumps(out_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nStep 1 報告已更新：{out_path}")


if __name__ == "__main__":
    main()
