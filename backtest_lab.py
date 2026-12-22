"""台股雙引擎量化策略 — 5 年期本地回測實驗室（backtest_lab.py）。

用途：
  在正式修改線上策略參數前，透過近 5 年真實還原日 K 線（含除權息與 0050 1 拆 4 還原），
  搭配真實台股手續費（0.1425%）、證交稅（個股 0.3% / ETF 0.1%）、零前視偏誤執行（T 日收盤訊號、
  T+1 日起計入報酬）、月頻換股、週頻主開關巡檢與 20% 災難底線，橫向比較 6 組策略變體：
    1. 0050_BuyHold       ：0050 純買進持有（大盤基準）
    2. v4.0_Base          ：50% 0050 擇時 ＋ 50% 動能 Top 4（無換股緩衝）
    3. v4.2_RankBuffer8   ：加入「買前 4、跌出前 8 才賣」換股緩衝
    4. v4.2_Skip5D        ：換股緩衝 ＋ 跳過近 5 日動能（避開最後一週急噴追高）
    5. v4.2_TrendR2       ：換股緩衝 ＋ 60 日趨勢平滑度 R² 加權（75% 動能 + 25% R²）
    6. v4.2_Hyst1.5%      ：換股緩衝 ＋ 0050 均線 ±1.5% 遲滯緩衝帶（降低盤整來回洗盤）

使用方式：
  .\.venv\Scripts\python.exe backtest_lab.py
  .\.venv\Scripts\python.exe backtest_lab.py --universe-size 120 --refresh-cache
"""

import argparse
import datetime
import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import free_tw_all_picker as picker

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "backtest_cache"

INITIAL_CAPITAL = 100000.0
BUY_FEE = 0.001425
SELL_FEE = 0.001425
STOCK_TAX = 0.003
ETF_TAX = 0.001
DISASTER_SL_PCT = 0.20
MAX_PAIR_CORR = 0.75
MAX_BIAS_60 = 0.35
MIN_AVG_VAL_20 = 100_000_000.0


@dataclass
class VariantConfig:
    """回測策略變體參數定義"""
    name: str
    label_zh: str
    top_n: int = 4
    rank_buffer_n: int = 4           # 4=無緩衝；8=買前4、跌出前8才賣
    skip_recent_days: int = 0        # 0=標準60/120日動能；5=跳過近5日動能
    r2_weight: float = 0.0           # 趨勢平滑度 R² 權重（0.0~0.35）
    switch_hyst_pct: float = 0.0     # 0050 均線遲滯緩衝帶（例如 0.015 代表 ±1.5%）
    buy_and_hold_0050: bool = False


def load_or_fetch_universe_data(
    universe_size: int = 120,
    period: str = "5y",
    refresh_cache: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """載入（或快取下載）0050.TW 與真總市值前 N 大台股近 5 年還原收盤價與成交金額矩陣"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    close_cache = CACHE_DIR / f"close_{period}_n{universe_size}.pkl"
    val_cache = CACHE_DIR / f"turnover_{period}_n{universe_size}.pkl"
    meta_cache = CACHE_DIR / f"meta_{period}_n{universe_size}.json"

    if (
        not refresh_cache
        and close_cache.exists()
        and val_cache.exists()
        and meta_cache.exists()
        and (time.time() - close_cache.stat().st_mtime) < 86400
    ):
        print(f"使用本地快取資料（{close_cache.name}）...")
        close_df = pd.read_pickle(close_cache)
        val_df = pd.read_pickle(val_cache)
        meta = json.loads(meta_cache.read_text(encoding="utf-8"))
        return close_df, val_df, meta

    picker.load_dotenv_file()
    print(f"正在取得全市場真總市值前 {universe_size} 大成分股清單...")
    twse_p = pd.DataFrame(picker.fetch_json("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"))
    twse_df = pd.DataFrame(
        {
            "Code": twse_p["Code"].astype(str).str.strip(),
            "Name": twse_p["Name"].astype(str).str.strip(),
            "Close": picker.to_num(twse_p["ClosingPrice"]),
            "Suffix": ".TW",
        }
    ).drop_duplicates(subset=["Code"])
    twse_df = twse_df[twse_df["Code"].str.fullmatch(r"\d{4}", na=False)]

    tpex_df = pd.DataFrame(columns=["Code", "Name", "Close", "Suffix"])
    try:
        tpex_p = pd.DataFrame(picker.fetch_json("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"))
        tpex_df = pd.DataFrame(
            {
                "Code": tpex_p[picker.find_col(tpex_p, ["SecuritiesCompanyCode", "Code"])].astype(str).str.strip(),
                "Name": tpex_p[picker.find_col(tpex_p, ["CompanyName", "Name"])].astype(str).str.strip(),
                "Close": picker.to_num(tpex_p[picker.find_col(tpex_p, ["Close", "ClosingPrice"])]),
                "Suffix": ".TWO",
            }
        ).drop_duplicates(subset=["Code"])
        tpex_df = tpex_df[tpex_df["Code"].str.fullmatch(r"\d{4}", na=False)]
    except Exception as e:
        print(f"警告：上櫃清單略過 -> {e}")

    all_df = pd.concat([twse_df, tpex_df], ignore_index=True)
    shares_df = picker.fetch_issued_shares_table()
    all_df = all_df.merge(shares_df, on="Code", how="inner")
    all_df["MarketCap"] = all_df["Close"] * all_df["SharesIssued"]
    top_df = all_df.sort_values("MarketCap", ascending=False).head(universe_size).copy()

    tickers = ["0050.TW"] + [f"{r['Code']}{r['Suffix']}" for _, r in top_df.iterrows()]
    print(f"正在高速下載 {len(tickers)} 檔標的近 {period} 還原日 K 線與成交量...")
    t0 = time.time()
    ohlcv_map = picker.fetch_ohlcv_batch(tickers, period=period, max_workers=8)
    print(f"下載完成：成功 {len(ohlcv_map)} / {len(tickers)} 檔（耗時 {time.time() - t0:.1f} 秒）")

    if "0050.TW" not in ohlcv_map or ohlcv_map["0050.TW"].empty:
        raise RuntimeError("無法取得 0050.TW 5 年歷史資料，回測中止。")

    # 用 FinMind 補齊 0050 尾端最新日
    df0050, source_0050 = picker.sync_0050_with_finmind(ohlcv_map["0050.TW"])
    ohlcv_map["0050.TW"] = df0050

    close_series = {}
    val_series = {}
    for tk, df in ohlcv_map.items():
        if len(df) >= 160:
            close_series[tk] = df["Close"]
            val_series[tk] = (df["Close"] * df["Volume"].fillna(0.0)).replace(0.0, np.nan)

    cal = ohlcv_map["0050.TW"].index
    close_df = pd.DataFrame(close_series).reindex(cal).ffill(limit=5)
    val_df = pd.DataFrame(val_series).reindex(cal).fillna(0.0)

    meta = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "period": period,
        "universe_size_requested": universe_size,
        "universe_loaded": int(close_df.shape[1] - 1),
        "start_date": close_df.index[0].strftime("%Y-%m-%d"),
        "end_date": close_df.index[-1].strftime("%Y-%m-%d"),
        "source_0050": source_0050,
    }
    close_df.to_pickle(close_cache)
    val_df.to_pickle(val_cache)
    meta_cache.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return close_df, val_df, meta


def compute_rolling_r2_60(log_close_df: pd.DataFrame) -> pd.DataFrame:
    """向量化計算每檔個股近 60 日對數收盤價對時間序列之線性回歸 R²（趨勢平滑度）"""
    window = 60
    x = np.arange(window, dtype=float)
    x_centered = x - x.mean()
    ss_x = float(np.sum(x_centered ** 2))

    arr = log_close_df.to_numpy(dtype=float)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=float)

    for i in range(window - 1, n_rows):
        sub = arr[i - window + 1 : i + 1, :]
        valid = np.all(np.isfinite(sub), axis=0)
        if not np.any(valid):
            continue
        y = sub[:, valid]
        y_mean = np.mean(y, axis=0)
        y_centered = y - y_mean
        ss_y = np.sum(y_centered ** 2, axis=0)
        cov_xy = x_centered @ y_centered
        # 僅獎勵正斜率趨勢，負斜率 R² 設為 0
        r2 = np.where((ss_y > 1e-12) & (cov_xy > 0), (cov_xy ** 2) / (ss_x * ss_y), 0.0)
        out[i, valid] = np.clip(r2, 0.0, 1.0)

    return pd.DataFrame(out, index=log_close_df.index, columns=log_close_df.columns)


def precompute_indicators(close_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    """一次預先計算所有變體共用的技術指標矩陣，讓多組變體回測於數秒內完成"""
    print("正在預先計算 5 年期技術指標矩陣（MA20/60/120、60/120日動能、Skip5D 動能、60日 R²）...")
    ret_df = close_df.pct_change()
    ma20 = close_df.rolling(20).mean()
    ma60 = close_df.rolling(60).mean()
    ma120 = close_df.rolling(120).mean()
    avg_val_20 = val_df.rolling(20).mean()
    bias60 = close_df / ma60 - 1.0

    mom60 = close_df / close_df.shift(60) - 1.0
    mom120 = close_df / close_df.shift(120) - 1.0
    comp_mom = 0.50 * mom60 + 0.50 * mom120

    # 跳過近 5 日動能（避開最後一週急噴追高）
    c_skip5 = close_df.shift(5)
    mom60_skip5 = c_skip5 / close_df.shift(65) - 1.0
    mom120_skip5 = c_skip5 / close_df.shift(125) - 1.0
    comp_mom_skip5 = 0.50 * mom60_skip5 + 0.50 * mom120_skip5

    log_close = np.log(close_df.where(close_df > 0))
    r2_60 = compute_rolling_r2_60(log_close)

    return {
        "ret": ret_df,
        "ma20": ma20,
        "ma60": ma60,
        "ma120": ma120,
        "avg_val_20": avg_val_20,
        "bias60": bias60,
        "comp_mom": comp_mom,
        "comp_mom_skip5": comp_mom_skip5,
        "r2_60": r2_60,
    }


def determine_regime_scale(
    p0: float,
    ma20_0: float,
    ma60_0: float,
    ma120_0: float,
    prev_scale: float | None,
    hyst_pct: float = 0.0,
) -> float:
    """判定 0050 主控開關倉位（0.0 / 0.5 / 1.0），支援可選 ±hyst_pct 遲滯緩衝帶"""
    if hyst_pct <= 0.0 or prev_scale is None:
        if p0 >= ma60_0:
            return 1.0
        if (p0 >= ma120_0) or (p0 >= ma20_0):
            return 0.5
        return 0.0

    up = 1.0 + hyst_pct
    dn = 1.0 - hyst_pct

    if prev_scale == 1.0:
        # 已滿倉：需跌破季線超過 hyst_pct 才降倉
        if p0 >= ma60_0 * dn:
            return 1.0
        if (p0 >= ma120_0 * dn) or (p0 >= ma20_0 * dn):
            return 0.5
        return 0.0
    elif prev_scale == 0.5:
        # 已半倉：需站上季線超過 hyst_pct 才升滿倉；雙破半年線與月線超過 hyst_pct 才轉空手
        if p0 >= ma60_0 * up:
            return 1.0
        if (p0 >= ma120_0 * dn) or (p0 >= ma20_0 * dn):
            return 0.5
        return 0.0
    else:
        # 已空手：需站上季線（含緩衝）升滿倉，或站回月線／半年線（含緩衝）升半倉
        if p0 >= ma60_0 * up:
            return 1.0
        if (p0 >= ma120_0 * up) or (p0 >= ma20_0 * up):
            return 0.5
        return 0.0


def build_event_dates(dates: pd.DatetimeIndex, start_idx: int) -> tuple[set[int], set[int]]:
    """找出每月 15 號後首個交易日（月頻換股日）與每週最後一個交易日（週頻巡檢日）"""
    monthly_rebal: set[int] = set()
    weekly_check: set[int] = set()
    seen_ym: set[tuple[int, int]] = set()

    for idx in range(start_idx, len(dates)):
        dt = dates[idx]
        ym = (dt.year, dt.month)
        if dt.day >= 15 and ym not in seen_ym:
            monthly_rebal.add(idx)
            seen_ym.add(ym)
        # 週頻巡檢：若下一交易日跨週或為最後一日
        if idx == len(dates) - 1 or dates[idx + 1].isocalendar().week != dt.isocalendar().week:
            weekly_check.add(idx)

    # 起始日強制建倉
    monthly_rebal.add(start_idx)
    return monthly_rebal, weekly_check


def simulate_variant(
    cfg: VariantConfig,
    close_df: pd.DataFrame,
    ind: dict,
    start_idx: int = 130,
) -> dict:
    """模擬單一策略變體之 5 年每日淨值（T 日收盤訊號、T+1 日套用部位，零前視偏誤）"""
    dates = close_df.index
    n_days = len(dates)
    sat_cols = [c for c in close_df.columns if c != "0050.TW"]

    if cfg.buy_and_hold_0050:
        s0 = close_df["0050.TW"].iloc[start_idx:]
        eq = (s0 / s0.iloc[0]) * INITIAL_CAPITAL * (1.0 - BUY_FEE)
        return compute_performance_metrics(cfg, eq, total_fee_drag=BUY_FEE, trade_count=1, avg_exposure=100.0)

    monthly_rebal, weekly_check = build_event_dates(dates, start_idx)
    ret_df = ind["ret"]
    ma20 = ind["ma20"]
    ma60 = ind["ma60"]
    ma120 = ind["ma120"]
    avg_val_20 = ind["avg_val_20"]
    bias60 = ind["bias60"]
    mom_mat = ind["comp_mom_skip5"] if cfg.skip_recent_days > 0 else ind["comp_mom"]
    r2_mat = ind["r2_60"]

    equity_vals = np.full(n_days - start_idx, np.nan, dtype=float)
    equity = INITIAL_CAPITAL
    weights: dict[str, float] = {}
    entry_prices: dict[str, float] = {}
    prev_scale: float | None = None
    total_fee_drag = 0.0
    trade_count = 0
    exposure_sum = 0.0

    def pick_satellites(day_idx: int, target_n: int, current_held: set[str]) -> list[str]:
        if target_n <= 0:
            return []
        c_row = close_df.iloc[day_idx]
        m20_row = ma20.iloc[day_idx]
        m60_row = ma60.iloc[day_idx]
        b60_row = bias60.iloc[day_idx]
        val_row = avg_val_20.iloc[day_idx]
        mom_row = mom_mat.iloc[day_idx]
        r2_row = r2_mat.iloc[day_idx]

        elig = []
        for tk in sat_cols:
            px = c_row[tk]
            if not (np.isfinite(px) and 15.0 <= px <= 2000.0):
                continue
            v20 = val_row[tk]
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
            r2v = r2_row[tk] if np.isfinite(r2_row[tk]) else 0.5
            elig.append((tk, float(mv), float(r2v)))

        if not elig:
            return []

        df_e = pd.DataFrame(elig, columns=["tk", "mom", "r2"])
        df_e["r_mom"] = df_e["mom"].rank(pct=True)
        if cfg.r2_weight > 0:
            df_e["r_r2"] = df_e["r2"].rank(pct=True)
            df_e["score"] = (1.0 - cfg.r2_weight) * df_e["r_mom"] + cfg.r2_weight * df_e["r_r2"]
        else:
            df_e["score"] = df_e["r_mom"]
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
        # 換股緩衝（Rank Buffer）：舊持股仍在合格前 rank_buffer_n 名內則優先續抱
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

    for idx in range(start_idx, n_days):
        # 1) 套用既有部位在當日的真實市場報酬（零前視偏誤）
        if idx > start_idx and weights:
            day_ret = 0.0
            for tk, w in weights.items():
                r_tk = ret_df.iloc[idx][tk]
                if np.isfinite(r_tk):
                    day_ret += w * float(r_tk)
            equity *= 1.0 + day_ret

        exposure_sum += sum(weights.values()) * 100.0
        equity_vals[idx - start_idx] = equity

        # 2) 收盤後檢查 20% 極端災難底線（僅針對衛星個股）
        stopped_tks = []
        for tk in list(weights.keys()):
            if tk == "0050.TW":
                continue
            ep = entry_prices.get(tk)
            px = close_df.iloc[idx][tk]
            if ep and np.isfinite(px) and px <= ep * (1.0 - DISASTER_SL_PCT):
                stopped_tks.append(tk)
        for tk in stopped_tks:
            w_out = weights.pop(tk, 0.0)
            entry_prices.pop(tk, None)
            cost = w_out * (SELL_FEE + STOCK_TAX)
            equity *= 1.0 - cost
            total_fee_drag += cost
            trade_count += 1

        # 3) 收盤後依月頻換股日或週頻巡檢日決定下一交易日起的新目標權重
        is_monthly = idx in monthly_rebal
        is_weekly = idx in weekly_check
        if not (is_monthly or is_weekly):
            continue

        p0 = float(close_df.iloc[idx]["0050.TW"])
        m20_0 = float(ma20.iloc[idx]["0050.TW"])
        m60_0 = float(ma60.iloc[idx]["0050.TW"])
        m120_0 = float(ma120.iloc[idx]["0050.TW"])
        new_scale = determine_regime_scale(p0, m20_0, m60_0, m120_0, prev_scale, cfg.switch_hyst_pct)

        regime_changed = (prev_scale is None) or (new_scale != prev_scale)
        if not is_monthly and not regime_changed:
            continue

        target_sat_n = cfg.top_n if new_scale == 1.0 else (max(1, cfg.top_n // 2) if new_scale == 0.5 else 0)
        new_weights: dict[str, float] = {}
        if new_scale > 0.0:
            new_weights["0050.TW"] = 0.50 * new_scale
            curr_sat_held = {tk for tk in weights if tk != "0050.TW"}
            chosen_sats = pick_satellites(idx, target_sat_n, curr_sat_held)
            unit_w = 0.50 / cfg.top_n
            for tk in chosen_sats:
                new_weights[tk] = unit_w

        # 計算換股真實交易稅費（續抱部位不重複扣費）
        rebal_cost = 0.0
        for tk in set(weights.keys()) | set(new_weights.keys()):
            old_w = weights.get(tk, 0.0)
            new_w = new_weights.get(tk, 0.0)
            if abs(new_w - old_w) < 1e-6:
                continue
            trade_count += 1
            if new_w > old_w:
                rebal_cost += (new_w - old_w) * BUY_FEE
            else:
                tax = ETF_TAX if tk == "0050.TW" else STOCK_TAX
                rebal_cost += (old_w - new_w) * (SELL_FEE + tax)

        if rebal_cost > 0:
            equity *= 1.0 - rebal_cost
            total_fee_drag += rebal_cost

        # 更新進場參考價（僅針對新進標的更新，續抱維持原進場價）
        for tk in list(entry_prices.keys()):
            if tk not in new_weights:
                entry_prices.pop(tk, None)
        for tk in new_weights:
            if tk != "0050.TW" and tk not in entry_prices:
                entry_prices[tk] = float(close_df.iloc[idx][tk])

        weights = new_weights
        prev_scale = new_scale
        equity_vals[idx - start_idx] = equity

    eq_series = pd.Series(equity_vals, index=dates[start_idx:], name=cfg.name)
    avg_exp = exposure_sum / max(1, (n_days - start_idx))
    return compute_performance_metrics(cfg, eq_series, total_fee_drag, trade_count, avg_exp)


def compute_performance_metrics(
    cfg: VariantConfig,
    eq_series: pd.Series,
    total_fee_drag: float,
    trade_count: int,
    avg_exposure: float,
) -> dict:
    """計算標準量化績效指標（累計報酬、CAGR、MDD、波動率、Sharpe、Calmar）"""
    daily_ret = eq_series.pct_change().dropna()
    n_days = len(eq_series)
    years = max(0.1, (eq_series.index[-1] - eq_series.index[0]).days / 365.25)

    total_ret_pct = (float(eq_series.iloc[-1]) / INITIAL_CAPITAL - 1.0) * 100.0
    cagr_pct = ((float(eq_series.iloc[-1]) / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0

    peaks = eq_series.cummax()
    dd_series = (eq_series / peaks - 1.0) * 100.0
    mdd_pct = float(dd_series.min())

    ann_vol_pct = float(daily_ret.std() * np.sqrt(252) * 100.0) if len(daily_ret) > 2 else 0.0
    sharpe = (float(daily_ret.mean()) * 252) / (float(daily_ret.std()) * np.sqrt(252)) if (len(daily_ret) > 2 and daily_ret.std() > 0) else 0.0
    calmar = cagr_pct / abs(mdd_pct) if mdd_pct < -0.01 else 0.0

    return {
        "name": cfg.name,
        "label_zh": cfg.label_zh,
        "years": round(years, 2),
        "days": n_days,
        "final_value_twd": round(float(eq_series.iloc[-1]), 0),
        "total_return_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "mdd_pct": round(mdd_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "avg_exposure_pct": round(avg_exposure, 1),
        "trade_count": int(trade_count),
        "total_fee_drag_pct": round(total_fee_drag * 100.0, 2),
        "equity_series": eq_series,
        "drawdown_series": dd_series,
    }


def plot_backtest_comparison(results: list[dict], output_path: Path) -> None:
    """輸出 5 年期多變體淨值曲線與回撤對照圖（英文標籤避免伺服器缺字）"""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 7.6), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    palette = {
        "0050_BuyHold": ("#64748b", "--", 1.8),
        "v4.0_Base": ("#0ea5e9", "-", 2.0),
        "v4.2_RankBuffer8": ("#1d4ed8", "-", 2.6),
        "v4.2_Skip5D": ("#10b981", "-", 1.9),
        "v4.2_TrendR2": ("#8b5cf6", "-", 1.9),
        "v4.2_Hyst1.5%": ("#f59e0b", "-", 1.9),
    }

    for r in results:
        name = r["name"]
        color, ls, lw = palette.get(name, ("#334155", "-", 1.8))
        label = f"{name} (CAGR {r['cagr_pct']:+.1f}%, MDD {r['mdd_pct']:.1f}%, Sharpe {r['sharpe']:.2f})"
        ax1.plot(r["equity_series"].index, r["equity_series"].values, label=label, color=color, linestyle=ls, linewidth=lw)
        ax2.plot(r["drawdown_series"].index, r["drawdown_series"].values, label=name, color=color, linestyle=ls, linewidth=max(1.2, lw - 0.5))

    ax1.set_facecolor("#f8fafc")
    ax1.axhline(INITIAL_CAPITAL, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax1.set_title("5-Year Backtest Lab: Dual-Engine Strategy Variants vs 0050 (TWD 100,000 Initial)", fontsize=13, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_ylabel("Portfolio Value (TWD)", fontsize=10, color="#334155")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    ax2.set_facecolor("#f8fafc")
    ax2.set_ylabel("Drawdown (%)", fontsize=10, color="#334155")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
    fig.autofmt_xdate(rotation=20)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"已輸出 5 年回測對照圖：{output_path}")


def build_backtest_html_snippet(results: list[dict], meta: dict) -> str:
    """產生可內嵌於 Email 週報的 5 年回測實驗室摘要 HTML 卡片"""
    rows_html = ""
    best_sharpe = max(r["sharpe"] for r in results)
    for r in results:
        is_best = r["sharpe"] == best_sharpe
        bg = "#eff6ff" if is_best else "#ffffff"
        badge = " ⭐" if is_best else ""
        rows_html += f"""
        <tr style="background-color: {bg}; border-bottom: 1px solid #e2e8f0;">
          <td style="padding: 8px 6px; font-weight: 700; color: #0f172a;">{r['name']}{badge}<br><span style="font-size: 10px; color: #64748b; font-weight: 400;">{r['label_zh']}</span></td>
          <td style="padding: 8px 6px; text-align: right; font-weight: 700; color: #dc2626;">{r['cagr_pct']:+.2f}%</td>
          <td style="padding: 8px 6px; text-align: right; color: #0f172a;">{r['total_return_pct']:+.1f}%</td>
          <td style="padding: 8px 6px; text-align: right; color: #16a34a; font-weight: 600;">{r['mdd_pct']:.2f}%</td>
          <td style="padding: 8px 6px; text-align: right; font-weight: 700; color: #1d4ed8;">{r['sharpe']:.2f}</td>
          <td style="padding: 8px 6px; text-align: right; color: #334155;">{r['calmar']:.2f}</td>
          <td style="padding: 8px 6px; text-align: right; color: #475569;">{r['avg_exposure_pct']:.1f}%</td>
          <td style="padding: 8px 6px; text-align: right; color: #475569;">{r['trade_count']} 次 / {r['total_fee_drag_pct']:.2f}%</td>
        </tr>
        """

    return f"""    <!-- BACKTEST_LAB_START -->
    <div style="padding: 18px 26px; background-color: #f8fafc; border-top: 1px solid #e2e8f0;">
      <div style="font-size: 14px; font-weight: 700; color: #0f172a; margin-bottom: 6px;">
        🧪 本地 5 年期回測實驗室對照結果（{meta['backtest_start']} ～ {meta['backtest_end']}｜10 萬元實盤稅費模擬）
      </div>
      <div style="font-size: 12px; color: #475569; margin-bottom: 10px;">
        樣本池：真總市值前 {meta['universe_loaded']} 大上市櫃龍頭（已含還原除權息與 0050 1 拆 4；註：因免費樣本以現有龍頭池回溯具存活者偏差，請以各變體之「相對增減與夏普值／回撤」為決策依據，完整曲線見附件 <code>backtest_lab_chart.png</code>）。
      </div>
      <div style="overflow-x: auto;">
        <table style="width: 100%; border-collapse: collapse; min-width: 780px; font-size: 12px; background: #ffffff; border: 1px solid #e2e8f0;">
          <thead>
            <tr style="background-color: #e2e8f0; color: #1e293b;">
              <th style="padding: 8px 6px; text-align: left;">策略變體</th>
              <th style="padding: 8px 6px; text-align: right;">年化 CAGR</th>
              <th style="padding: 8px 6px; text-align: right;">累計報酬</th>
              <th style="padding: 8px 6px; text-align: right;">最大回撤 MDD</th>
              <th style="padding: 8px 6px; text-align: right;">Sharpe</th>
              <th style="padding: 8px 6px; text-align: right;">Calmar</th>
              <th style="padding: 8px 6px; text-align: right;">平均倉位</th>
              <th style="padding: 8px 6px; text-align: right;">交易次數／稅費損耗</th>
            </tr>
          </thead>
          <tbody>
            {rows_html}
          </tbody>
        </table>
      </div>
    </div>
    <!-- BACKTEST_LAB_END -->"""


def run_backtest_lab(universe_size: int = 120, refresh_cache: bool = False) -> dict:
    """執行 6 組策略變體之 5 年橫向對照實驗，輸出 CSV、JSON、HTML 與圖表"""
    close_df, val_df, meta = load_or_fetch_universe_data(
        universe_size=universe_size,
        period="5y",
        refresh_cache=refresh_cache,
    )
    ind = precompute_indicators(close_df, val_df)
    start_idx = 130
    meta["backtest_start"] = close_df.index[start_idx].strftime("%Y-%m-%d")
    meta["backtest_end"] = close_df.index[-1].strftime("%Y-%m-%d")

    variants = [
        VariantConfig("0050_BuyHold", "0050 買進持有（大盤基準）", buy_and_hold_0050=True),
        VariantConfig("v4.0_Base", "50% 0050 擇時 ＋ 50% 動能 Top 4（無緩衝）", top_n=4, rank_buffer_n=4),
        VariantConfig("v4.2_RankBuffer8", "加入換股緩衝（買前 4、跌出前 8 才賣）", top_n=4, rank_buffer_n=8),
        VariantConfig("v4.2_Skip5D", "換股緩衝 ＋ 跳過近 5 日動能（防短線追高）", top_n=4, rank_buffer_n=8, skip_recent_days=5),
        VariantConfig("v4.2_TrendR2", "換股緩衝 ＋ 60日趨勢平滑度 R² 加權", top_n=4, rank_buffer_n=8, r2_weight=0.25),
        VariantConfig("v4.2_Hyst1.5%", "換股緩衝 ＋ 0050 均線 ±1.5% 防洗盤遲滯帶", top_n=4, rank_buffer_n=8, switch_hyst_pct=0.015),
    ]

    results = []
    for v in variants:
        res = simulate_variant(v, close_df, ind, start_idx=start_idx)
        results.append(res)

    table_rows = [
        {k: val for k, val in r.items() if k not in ("equity_series", "drawdown_series")}
        for r in results
    ]
    res_df = pd.DataFrame(table_rows)

    print(f"\n================ 5 年本地回測實驗室總表（{meta['backtest_start']} ～ {meta['backtest_end']}）================")
    print("（註：以現行真總市值龍頭池回溯，具存活者偏差，請重點比較各策略變體間之相對增減、MDD、Sharpe 與稅費損耗）")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)
    print(res_df[["name", "cagr_pct", "total_return_pct", "mdd_pct", "sharpe", "calmar", "avg_exposure_pct", "trade_count", "total_fee_drag_pct"]].to_string(index=False))

    csv_path = BASE_DIR / "backtest_comparison.csv"
    json_path = BASE_DIR / "backtest_comparison.json"
    chart_path = BASE_DIR / "backtest_lab_chart.png"
    html_path = BASE_DIR / "backtest_summary.html"

    res_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(
        json.dumps({"meta": meta, "results": table_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    plot_backtest_comparison(results, chart_path)
    html_path.write_text(build_backtest_html_snippet(results, meta), encoding="utf-8")
    print(f"已匯出：{csv_path.name}、{json_path.name}、{chart_path.name} 與 {html_path.name}")
    return {"meta": meta, "results": table_rows}


def main():
    parser = argparse.ArgumentParser(description="台股雙引擎量化策略 — 5 年本地回測實驗室")
    parser.add_argument("--universe-size", type=int, default=120, help="回測真市值龍頭池檔數（預設：120）")
    parser.add_argument("--refresh-cache", action="store_true", help="忽略本地快取重新下載 5 年歷史股價")
    args = parser.parse_args()
    run_backtest_lab(universe_size=args.universe_size, refresh_cache=args.refresh_cache)


if __name__ == "__main__":
    main()
