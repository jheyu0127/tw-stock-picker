"""台股雙引擎長短線模型 — 10 年期去重複／零前視 CPCV + PBO + DSR 實證驗證與停損利優化（model_validation_v5.py）。

徹底修正過去回測中的四大過度樂觀來源：
  1. 靜態期末市值選池（存活者偏差）→ 全面強制 Point-in-Time（PIT）歷史當下 60 日均成交額動態入池。
  2. 每日重疊 7 日訊號重複計分 → 強制單股非重疊冷卻去重（purge_overlapping_signals），還原真實獨立勝率與 PF。
  3. 同日收盤停損／Open=Close 回填／實盤與回測停利規則脫鉤 → 全面改採嚴格 T+1 開盤成交（含隔夜跳空＋0.20% 單邊滑價＋法定稅費＋零股整數取整），並對齊實盤與回測之停損／停利／移動停利邏輯。
  4. 反覆窺視同一 OOS 區間調參 → 引入 AFML 組合淨化交叉驗證（CPCV, embargo=10 日）、回測過度擬合機率（PBO）、平減夏普比率（DSR）與 Anchored Purged Walk-Forward 樣本外串接檢定。

使用方式：
  python -u model_validation_v5.py
"""
from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import datetime
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

import free_tw_all_picker as picker
import robustness_audit as ra
from core.config import BASE_DIR, CACHE_DIR
from core.validation import (
    block_bootstrap_ci,
    compute_annualized_sharpe,
    compute_cpcv_pbo,
    deflated_sharpe_ratio,
    make_purged_walk_forward_folds,
    probabilistic_sharpe_ratio,
    purge_overlapping_signals,
    sanitize_corporate_action_splits,
)

OUT_REPORT = BASE_DIR / "reports" / "model_validation_v5_report.json"

INITIAL_CAPITAL = 100000.0
TARGET_SLOTS = 4
BUY_FEE = 0.001425
SELL_FEE = 0.001425
MIN_FEE_TWD = 1.0
STOCK_TAX = 0.003
SLIPPAGE_ONE_WAY = 0.0020
GAP_ABORT_PCT = 0.030
MIN_AVG_VAL_20 = 150_000_000.0
MAX_PAIR_CORR = 0.70
RF_ANNUAL = 0.015


def fetch_yahoo_full_dual_ohlcv(ticker: str, period: str = "10y", retries: int = 3) -> pd.DataFrame:
    """抓取 Yahoo v8 完整 OHLCV（還原 Open/High/Low/Close ＋ 原始 RawOpen/RawClose ＋ Volume）。
    嚴禁將缺失 Open 以當日 Close 回填！
    """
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
                time.sleep(0.35)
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
            raw_h = pd.to_numeric(q.get("high"), errors="coerce")
            raw_l = pd.to_numeric(q.get("low"), errors="coerce")
            vol = pd.to_numeric(q.get("volume"), errors="coerce")

            if adj_close and any(v is not None for v in adj_close):
                adj_c = pd.to_numeric(adj_close, errors="coerce")
            else:
                adj_c = raw_c.copy()

            adj_ratio = np.where((raw_c > 0) & np.isfinite(raw_c) & np.isfinite(adj_c), adj_c / raw_c, 1.0)
            df = pd.DataFrame(
                {
                    "Open": raw_o * adj_ratio,
                    "High": raw_h * adj_ratio,
                    "Low": raw_l * adj_ratio,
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
                time.sleep(0.45)
    return pd.DataFrame()


def load_or_build_10y_panel(universe_size: int = 240, refresh: bool = False) -> tuple[dict[str, pd.DataFrame], dict]:
    """建立或讀取 10 年期寬母體雙軌 OHLCV 面板（強制涵蓋傳產／塑化／鋼鐵／航運／面板／生技／金融降低存活者偏差）。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_pkl = CACHE_DIR / f"clean_full_ohlcv_10y_n{universe_size}.pkl"
    cache_meta = CACHE_DIR / f"clean_full_ohlcv_10y_n{universe_size}.json"
    if not refresh and cache_pkl.exists() and cache_meta.exists():
        print(f"載入本地 10 年期完整雙軌快取：{cache_pkl.name}")
        return pd.read_pickle(cache_pkl), json.loads(cache_meta.read_text(encoding="utf-8"))

    picker.load_dotenv_file()
    print(f"正在組建寬母體清單（目標 {universe_size} 檔：市值前段 + 高成交額 + 傳統景氣循環股降低存活者偏差）...")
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

    # 強制納入曾居台股主流但近數年表現落後或大起大落的景氣循環／傳產／面板／塑化／生技龍頭（對抗存活者偏差）
    fallen_and_cyclical = [
        "1301", "1303", "1326", "6505", "2002", "1101", "1102", "1402", "2105",
        "2409", "3481", "6116", "2337", "2344", "2408", "6770", "2498", "3008",
        "2603", "2609", "2615", "2610", "2618", "2606", "2637", "2881", "2882",
        "2886", "2891", "2884", "2885", "2892", "5880", "2880", "2883", "2887",
        "4743", "4147", "1795", "6446", "9910", "1476", "1477", "2912", "1216",
        "2412", "3045", "4904", "2207", "2324", "2353", "2474", "4938", "2352",
    ]
    n_mcap = int(universe_size * 0.65)
    by_mcap = all_df.sort_values("MarketCap", ascending=False).head(n_mcap)
    must_inc = all_df[all_df["Code"].isin(fallen_and_cyclical) & (~all_df["Code"].isin(by_mcap["Code"]))]
    used = set(by_mcap["Code"]) | set(must_inc["Code"])
    rem_n = max(0, universe_size - len(used))
    by_tv = all_df[~all_df["Code"].isin(used)].sort_values("TradeValue", ascending=False).head(rem_n)
    top_df = pd.concat([by_mcap, must_inc, by_tv], ignore_index=True).drop_duplicates(subset=["Code"]).head(universe_size)

    tickers = ["0050.TW"] + [f"{r['Code']}{r['Suffix']}" for _, r in top_df.iterrows()]
    print(f"正在並發下載 {len(tickers)} 檔近 10 年完整 OHLCV（單次抓取並快取，絕不重複拉取）...")
    t0 = time.time()
    raw_map: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = {pool.submit(fetch_yahoo_full_dual_ohlcv, tk, "10y", 3): tk for tk in tickers}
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
    fields = ["Open", "High", "Low", "Close", "RawOpen", "RawClose", "Volume"]
    aligned = {f: {} for f in fields}
    for tk, df in raw_map.items():
        if len(df) < 160:
            continue
        for f in fields:
            aligned[f][tk] = df[f]

    panels = {
        "Close": pd.DataFrame(aligned["Close"]).reindex(cal).ffill(limit=3),
        "RawClose": pd.DataFrame(aligned["RawClose"]).reindex(cal).ffill(limit=3),
        "Open": pd.DataFrame(aligned["Open"]).reindex(cal),
        "High": pd.DataFrame(aligned["High"]).reindex(cal),
        "Low": pd.DataFrame(aligned["Low"]).reindex(cal),
        "RawOpen": pd.DataFrame(aligned["RawOpen"]).reindex(cal),
        "Volume": pd.DataFrame(aligned["Volume"]).reindex(cal).fillna(0.0),
    }
    panels["Turnover"] = panels["RawClose"] * panels["Volume"]
    panels, split_fixes = sanitize_corporate_action_splits(panels)
    print(f"已完成企業行動／分割斷層修復：共修正 {len(split_fixes)} 筆異常斷層")

    meta = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "universe_requested": universe_size,
        "universe_loaded": int(panels["Close"].shape[1] - 1),
        "start_date": cal[0].strftime("%Y-%m-%d"),
        "end_date": cal[-1].strftime("%Y-%m-%d"),
        "split_fixes_count": len(split_fixes),
    }
    pd.to_pickle(panels, cache_pkl)
    cache_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return panels, meta


def precompute_short_term_features(panels: dict[str, pd.DataFrame], pit_top_k: int = 150) -> dict:
    """向量化預計算短線訊號矩陣與 PIT 動態流動性遮罩（完全零前視）。"""
    c_df = panels["Close"]
    o_df = panels["Open"]
    h_df = panels["High"]
    l_df = panels["Low"]
    rc_df = panels["RawClose"]
    ro_df = panels["RawOpen"]
    v_df = panels["Volume"]
    tv_df = panels["Turnover"]

    dates = c_df.index
    cols = list(c_df.columns)
    sat_mask_1d = np.array([tk != "0050.TW" for tk in cols], dtype=bool)
    idx_0050 = cols.index("0050.TW")

    c = c_df.to_numpy(dtype=float)
    o = o_df.to_numpy(dtype=float)
    h = h_df.to_numpy(dtype=float)
    l = l_df.to_numpy(dtype=float)
    rc = rc_df.to_numpy(dtype=float)
    ro = ro_df.to_numpy(dtype=float)
    v = v_df.to_numpy(dtype=float)

    ret1_df = c_df.pct_change()
    ret1 = ret1_df.to_numpy(dtype=float)
    unbounded_20d = (ret1_df.abs() > 0.115).rolling(20, min_periods=1).max().fillna(0.0).to_numpy(dtype=float) > 0.5

    ret5 = (c_df / c_df.shift(5) - 1.0).to_numpy(dtype=float)
    ma10_prev = c_df.rolling(10).mean().shift(1).to_numpy(dtype=float)
    ma20 = c_df.rolling(20).mean().to_numpy(dtype=float)
    ma60 = c_df.rolling(60).mean().to_numpy(dtype=float)
    avg_val_20 = tv_df.rolling(20).mean().to_numpy(dtype=float)
    avg_val_60 = tv_df.rolling(60).mean().to_numpy(dtype=float)
    avg_vol_20 = v_df.rolling(20).mean().to_numpy(dtype=float)

    mom60 = (c_df / c_df.shift(60) - 1.0).to_numpy(dtype=float)
    mom120 = (c_df / c_df.shift(120) - 1.0).to_numpy(dtype=float)
    bias60 = (c_df / c_df.rolling(60).mean() - 1.0).to_numpy(dtype=float)
    high20_prev = h_df.rolling(20).max().shift(1).to_numpy(dtype=float)
    low_prev = l_df.shift(1).to_numpy(dtype=float)

    # ATR14%（供自適應停損／停利對照測試）
    prev_c_df = c_df.shift(1)
    tr_df = np.maximum(h_df - l_df, np.maximum((h_df - prev_c_df).abs(), (l_df - prev_c_df).abs()))
    atr14_pct = (tr_df.rolling(14).mean() / c_df.replace(0.0, np.nan)).to_numpy(dtype=float)

    delta = c_df.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    rs2 = gain.ewm(alpha=0.5, adjust=False, min_periods=2).mean() / loss.ewm(alpha=0.5, adjust=False, min_periods=2).mean().replace(0.0, np.nan)
    rsi2_prev = (100.0 - (100.0 / (1.0 + rs2))).fillna(50.0).shift(1).to_numpy(dtype=float)

    r2_60 = np.nan_to_num(ra.compute_rolling_r2_60(np.log(c_df.where(c_df > 0))).to_numpy(dtype=float), nan=0.0)

    c0 = c_df["0050.TW"]
    p0 = c0.to_numpy(dtype=float)
    ma20_0 = c0.rolling(20).mean().to_numpy(dtype=float)
    ma60_0 = c0.rolling(60).mean().to_numpy(dtype=float)
    log_r0 = np.log(c0 / c0.shift(1))
    vol10_0 = (log_r0.rolling(10).std() * np.sqrt(252.0) * 100.0).to_numpy(dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        vol_ratio = np.where(avg_vol_20 > 0, v / avg_vol_20, 0.0)
        base_elig = (
            sat_mask_1d[None, :]
            & (~unbounded_20d)
            & np.isfinite(c) & np.isfinite(o) & np.isfinite(rc)
            & (rc >= 20.0) & (rc <= 1500.0)
            & np.isfinite(avg_val_20) & (avg_val_20 >= MIN_AVG_VAL_20)
            & np.isfinite(ma20) & np.isfinite(ma60) & np.isfinite(mom60) & np.isfinite(bias60) & np.isfinite(ret1)
            & (ret1 >= -0.085) & (ret1 <= 0.085)
        )
        m120_safe = np.where(np.isfinite(mom120), mom120, mom60)
        qual_mom = (0.65 * mom60 + 0.35 * m120_safe) * (0.75 + 0.25 * r2_60)

        masks = {
            "B": base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.20) & np.isfinite(high20_prev) & (c > high20_prev) & (vol_ratio >= 1.8) & (ret1 >= 0.02) & (ret1 <= 0.085) & (bias60 <= 0.25),
            "C": base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.20) & np.isfinite(low_prev) & np.isfinite(ma10_prev) & (low_prev <= ma10_prev) & (c > o) & (ret1 >= 0.015) & (ret1 <= 0.07) & (bias60 <= 0.22),
            "K": base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.18) & np.isfinite(rsi2_prev) & (rsi2_prev < 25.0) & (c > o) & (ret1 >= 0.008) & (ret1 <= 0.065) & (bias60 <= 0.22),
            "W": base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.15) & np.isfinite(ret5) & (ret5 <= 0.0) & (ret1 >= -0.05) & (ret1 <= 0.045) & (bias60 <= 0.22),
            "M": base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.0),
        }
        scores = {
            "B": 100.0 + mom60 * 45.0 + vol_ratio * 4.5,
            "C": 96.0 + mom60 * 45.0 + r2_60 * 10.0,
            "K": 92.0 + mom60 * 40.0 + (25.0 - rsi2_prev) * 0.30,
            "W": 88.0 + qual_mom * 70.0,
            "M": 75.0 + qual_mom * 85.0,
        }

    # PIT 動態 60 日成交額 Top-K 入池（消除期末市值存活者偏差）
    n_rows, n_cols = c.shape
    pit_mask = np.zeros((n_rows, n_cols), dtype=bool)
    for i in range(60, n_rows):
        row_v = np.where(sat_mask_1d & np.isfinite(avg_val_60[i]), avg_val_60[i], -1.0)
        valid_n = int((row_v > 0).sum())
        if valid_n <= pit_top_k:
            pit_mask[i] = row_v > 0
        else:
            top_idx = np.argpartition(row_v, -pit_top_k)[-pit_top_k:]
            pit_mask[i, top_idx] = True

    with np.errstate(invalid="ignore"):
        gate_open = np.isfinite(p0) & np.isfinite(ma60_0) & (p0 >= ma60_0) & (~(np.isfinite(vol10_0) & (vol10_0 >= 25.0)))
        in_defense = (np.isfinite(p0) & np.isfinite(ma20_0) & (p0 < ma20_0)) | (np.isfinite(vol10_0) & (vol10_0 >= 18.0))

    return {
        "dates": dates,
        "cols": cols,
        "c": c,
        "o": o,
        "h": h,
        "l": l,
        "rc": rc,
        "ro": ro,
        "v": v,
        "ret1": ret1,
        "atr14_pct": atr14_pct,
        "masks": masks,
        "scores": scores,
        "pit_mask": pit_mask,
        "gate_open": gate_open,
        "in_defense": in_defense,
        "idx_0050": idx_0050,
    }


@dataclass(frozen=True)
class ShortExitConfig:
    name: str
    label_zh: str
    sl_pct: float                 # 負數，例如 -0.09 代表收盤跌破 -9% 於 T+1 開盤停損
    tp_pct: float | None          # None 代表不設固定停利上限；正數（如 0.14）代表收盤漲達 +14% 於 T+1 開盤停利
    hold_days: int = 7
    be_arm_pct: float | None = None
    be_exit_pct: float | None = None
    trail_arm_pct: float | None = None
    trail_drop_pct: float | None = None
    allow_rollover: bool = True
    use_defense_half: bool = True
    use_w_in_defense: bool = True
    same_day_close_exit_bug: bool = False  # 僅供 A/B 揭露舊版前視偏誤膨脹量


def simulate_short_portfolio(
    cfg: ShortExitConfig,
    feat: dict,
    start_idx: int = 130,
    end_idx: int | None = None,
    use_pit: bool = True,
) -> dict:
    """嚴格零前視 T+1 開盤進出＋零股整數取整＋相關係數去重之 4 檔短線帳本模擬器。"""
    dates = feat["dates"]
    c, o, ro, v, ret1 = feat["c"], feat["o"], feat["ro"], feat["v"], feat["ret1"]
    n_days = len(dates) if end_idx is None else min(len(dates), end_idx)
    u_mask = feat["pit_mask"] if use_pit else np.ones_like(c, dtype=bool)

    cash = INITIAL_CAPITAL
    positions: dict[int, dict] = {}
    pending_entries: list[tuple[int, str, float]] = []
    pending_exits: dict[int, str] = {}
    trades: list[dict] = []
    eq_vals = np.full(n_days - start_idx, np.nan, dtype=float)

    def _too_corr(j_cand: int, chosen_js: list[int], day_i: int) -> bool:
        if not chosen_js:
            return False
        s0 = max(0, day_i - 59)
        x = ret1[s0 : day_i + 1, j_cand]
        for jc in chosen_js:
            y = ret1[s0 : day_i + 1, jc]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 20:
                xm = x[ok] - x[ok].mean()
                ym = y[ok] - y[ok].mean()
                denom = np.sqrt((xm * xm).sum() * (ym * ym).sum())
                if denom > 1e-12 and float((xm * ym).sum() / denom) > MAX_PAIR_CORR:
                    return True
        return False

    for idx in range(start_idx, n_days):
        dt = dates[idx]

        # 1) 開盤優先執行 T-1 收盤觸發之出場（嚴格承受隔夜跳空與 0.20% 滑價）
        for j, reason in list(pending_exits.items()):
            if j not in positions:
                pending_exits.pop(j, None)
                continue
            op_adj = o[idx, j]
            if not (np.isfinite(op_adj) and op_adj > 0 and v[idx, j] > 0):
                continue
            pos = positions.pop(j)
            pending_exits.pop(j, None)
            sell_p = float(op_adj) * (1.0 - SLIPPAGE_ONE_WAY)
            gross = pos["units"] * sell_p
            fee = max(MIN_FEE_TWD, gross * SELL_FEE)
            tax = gross * STOCK_TAX
            net = max(0.0, gross - fee - tax)
            cash += net
            trades.append({
                "entry_date": pos["entry_date"],
                "exit_date": dt,
                "ticker": feat["cols"][j],
                "strat": pos["strat"],
                "reason": reason,
                "hold_days": idx - pos["entry_idx"],
                "net_ret": (net / pos["cost_cash"]) - 1.0,
            })

        # 2) 開盤執行昨日排定之進場
        for j, stag, sz_mult in pending_entries:
            if len(positions) >= TARGET_SLOTS or j in positions:
                continue
            op_adj, op_raw, prev_c = o[idx, j], ro[idx, j], c[idx - 1, j]
            if not (np.isfinite(op_adj) and op_adj > 0 and np.isfinite(prev_c) and prev_c > 0 and v[idx, j] > 0):
                continue
            if (float(op_adj) / float(prev_c) - 1.0) > GAP_ABORT_PCT:
                continue
            curr_eq = cash + sum(
                p["units"] * float(o[idx, jj] if np.isfinite(o[idx, jj]) else c[idx - 1, jj])
                for jj, p in positions.items()
            )
            slot_budget = min((curr_eq / TARGET_SLOTS) * sz_mult, cash * 0.995)
            if slot_budget < 3000.0:
                continue
            buy_adj = float(op_adj) * (1.0 + SLIPPAGE_ONE_WAY)
            if np.isfinite(op_raw) and op_raw > 0:
                buy_raw = float(op_raw) * (1.0 + SLIPPAGE_ONE_WAY)
                est_fee = max(MIN_FEE_TWD, slot_budget * BUY_FEE)
                n_sh = int(max(0.0, slot_budget - est_fee) // buy_raw)
                if n_sh <= 0:
                    continue
                gross_spend = n_sh * buy_raw
                fee = max(MIN_FEE_TWD, gross_spend * BUY_FEE)
                while n_sh > 0 and (gross_spend + fee) > cash:
                    n_sh -= 1
                    gross_spend = n_sh * buy_raw
                    fee = max(MIN_FEE_TWD, gross_spend * BUY_FEE)
                if n_sh <= 0:
                    continue
                units = gross_spend / buy_adj
                tot_spend = gross_spend + fee
            else:
                fee = max(MIN_FEE_TWD, slot_budget * BUY_FEE)
                units = (slot_budget - fee) / buy_adj
                tot_spend = slot_budget
            cash -= tot_spend
            positions[j] = {
                "strat": stag,
                "entry_idx": idx,
                "roll_idx": idx,
                "entry_date": dt,
                "entry_adj": buy_adj,
                "peak_adj": buy_adj,
                "units": units,
                "cost_cash": tot_spend,
            }
        pending_entries = []

        # 3) 掃描當日 Top 4 雷達榜單
        in_def = bool(feat["in_defense"][idx]) and cfg.use_defense_half
        size_mult = 0.50 if in_def else 1.00
        active_archs = ["B", "C", "K", "W", "M"] if (cfg.use_w_in_defense and in_def) else ["B", "C", "K", "M"]

        today_top4_set: set[int] = set()
        raw_cands: list[tuple[int, float, int, str]] = []
        if feat["gate_open"][idx] and idx < n_days - 1:
            seen_j: set[int] = set()
            for tr, arch in enumerate(active_archs):
                for j in np.flatnonzero(feat["masks"][arch][idx] & u_mask[idx]):
                    jj = int(j)
                    if jj in seen_j:
                        continue
                    seen_j.add(jj)
                    sc = float(feat["scores"][arch][idx, jj])
                    raw_cands.append((-tr, sc, jj, arch))
            raw_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            dedup_js: list[int] = []
            for _, _, jj, _ in raw_cands:
                if len(dedup_js) >= TARGET_SLOTS:
                    break
                if not _too_corr(jj, dedup_js, idx):
                    dedup_js.append(jj)
            today_top4_set = set(dedup_js)

        # 4) 收盤估值與停損／停利／保本／移動停利／時間停損判定
        to_close_now: list[tuple[int, float, str]] = []
        for j, pos in list(positions.items()):
            px = c[idx, j]
            if not (np.isfinite(px) and px > 0):
                continue
            px_f = float(px)
            if px_f > pos["peak_adj"]:
                pos["peak_adj"] = px_f
            cur_ret = px_f / pos["entry_adj"] - 1.0
            peak_ret = pos["peak_adj"] / pos["entry_adj"] - 1.0
            drop_from_peak = px_f / pos["peak_adj"] - 1.0
            hold_d = idx - pos["roll_idx"] + 1

            exit_reason = None
            if cur_ret <= cfg.sl_pct:
                exit_reason = "SL"
            elif cfg.tp_pct is not None and cur_ret >= cfg.tp_pct:
                exit_reason = "TP"
            elif cfg.be_arm_pct is not None and cfg.be_exit_pct is not None and peak_ret >= cfg.be_arm_pct and cur_ret <= cfg.be_exit_pct:
                exit_reason = "BE"
            elif cfg.trail_arm_pct is not None and cfg.trail_drop_pct is not None and peak_ret >= cfg.trail_arm_pct and drop_from_peak <= -cfg.trail_drop_pct:
                exit_reason = "TRAIL"
            elif hold_d >= cfg.hold_days:
                if cfg.allow_rollover and (j in today_top4_set) and feat["gate_open"][idx]:
                    pos["roll_idx"] = idx
                else:
                    exit_reason = f"TIME{cfg.hold_days}"

            if exit_reason:
                if cfg.same_day_close_exit_bug:
                    to_close_now.append((j, px_f, exit_reason))
                else:
                    pending_exits[j] = exit_reason

        for j, raw_px, rsn in to_close_now:
            pos = positions.pop(j)
            sell_p = raw_px * (1.0 - SLIPPAGE_ONE_WAY)
            gross = pos["units"] * sell_p
            fee = max(MIN_FEE_TWD, gross * SELL_FEE)
            tax = gross * STOCK_TAX
            net = max(0.0, gross - fee - tax)
            cash += net
            trades.append({
                "entry_date": pos["entry_date"],
                "exit_date": dt,
                "ticker": feat["cols"][j],
                "strat": pos["strat"],
                "reason": rsn,
                "hold_days": idx - pos["entry_idx"] + 1,
                "net_ret": (net / pos["cost_cash"]) - 1.0,
            })

        pos_val = sum(
            p["units"] * float(c[idx, j])
            for j, p in positions.items()
            if np.isfinite(c[idx, j]) and c[idx, j] > 0
        )
        eq_vals[idx - start_idx] = cash + pos_val

        # 5) 排入明日新進訊號
        if feat["gate_open"][idx] and idx < n_days - 1:
            staying_js = [j for j in positions if j not in pending_exits]
            free_slots = TARGET_SLOTS - len(staying_js)
            if free_slots > 0:
                for _, _, jj, arch in raw_cands:
                    if len(pending_entries) >= free_slots:
                        break
                    if jj in positions:
                        continue
                    if not _too_corr(jj, staying_js + [x[0] for x in pending_entries], idx):
                        pending_entries.append((jj, arch, size_mult))

    eq_s = pd.Series(eq_vals, index=dates[start_idx:n_days], name=cfg.name)
    dr = eq_s.pct_change().dropna()
    years = max(0.1, (eq_s.index[-1] - eq_s.index[0]).days / 365.25)
    cagr = ((float(eq_s.iloc[-1]) / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0
    mdd = float((eq_s / eq_s.cummax() - 1.0).min() * 100.0)
    calmar = (cagr / abs(mdd)) if mdd < -1e-6 else 0.0
    sharpe = compute_annualized_sharpe(dr, rf_annual=RF_ANNUAL)
    psr = probabilistic_sharpe_ratio(dr, benchmark_sr_annual=0.0, rf_annual=RF_ANNUAL)

    def _tsum(tlist: list[dict]) -> dict:
        if not tlist:
            return {"n": 0, "win_pct": 0.0, "pf": 0.0, "exp_pct": 0.0, "avg_win_pct": 0.0, "avg_loss_pct": 0.0}
        arr = np.array([t["net_ret"] for t in tlist], dtype=float)
        w, ls = arr[arr > 0], arr[arr <= 0]
        pf = float(w.sum() / abs(ls.sum())) if (len(ls) > 0 and abs(ls.sum()) > 1e-9) else 0.0
        return {
            "n": len(tlist),
            "win_pct": round(float((arr > 0).mean() * 100.0), 1),
            "pf": round(pf, 2),
            "exp_pct": round(float(arr.mean() * 100.0), 2),
            "avg_win_pct": round(float(w.mean() * 100.0), 2) if len(w) else 0.0,
            "avg_loss_pct": round(float(ls.mean() * 100.0), 2) if len(ls) else 0.0,
        }

    reason_cnt: dict[str, int] = {}
    for t in trades:
        reason_cnt[t["reason"]] = reason_cnt.get(t["reason"], 0) + 1

    # 分年績效拆解（誠實檢驗 2018 / 2020 / 2022 空頭與 2023-2026 多頭）
    yearly_ret = {}
    for yr, grp in eq_s.groupby(eq_s.index.year):
        if len(grp) >= 20:
            yearly_ret[str(yr)] = round((float(grp.iloc[-1]) / float(grp.iloc[0]) - 1.0) * 100.0, 1)

    return {
        "name": cfg.name,
        "label_zh": cfg.label_zh,
        "sl_pct": cfg.sl_pct,
        "tp_pct": cfg.tp_pct,
        "hold_days": cfg.hold_days,
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "psr": round(psr, 4),
        "trades": _tsum(trades),
        "exit_reasons": reason_cnt,
        "yearly_ret_pct": yearly_ret,
        "daily_returns": dr,
        "equity_series": eq_s,
    }


def audit_overlapping_signal_inflation(feat: dict, start_idx: int = 130) -> dict:
    """量化揭露「每日重疊訊號重複抽樣」vs「單股非重疊冷卻去重」的統計膨脹差異。"""
    c, o, v = feat["c"], feat["o"], feat["v"]
    n_rows, n_cols = c.shape
    hold = 7
    sl = -0.09
    max_t = n_rows - hold - 2

    out = {}
    for arch in ["B", "C", "K", "W", "M"]:
        raw_events = []
        for i in range(start_idx, max_t):
            if not feat["gate_open"][i]:
                continue
            js = np.flatnonzero(feat["masks"][arch][i] & feat["pit_mask"][i])
            if len(js) == 0:
                continue
            sc = feat["scores"][arch][i, js]
            top_js = js[np.argsort(sc)[::-1][:4]]
            for j in top_js:
                ent_o = o[i + 1, j]
                prev_c = c[i, j]
                if not (np.isfinite(ent_o) and ent_o > 0 and v[i + 1, j] > 0 and np.isfinite(prev_c) and prev_c > 0):
                    continue
                if (ent_o / prev_c - 1.0) > GAP_ABORT_PCT:
                    continue
                buy_p = ent_o * (1.0 + SLIPPAGE_ONE_WAY)
                exit_p = o[i + 1 + hold, j]
                if not (np.isfinite(exit_p) and exit_p > 0):
                    exit_p = c[i + hold, j]
                for k in range(1, hold + 1):
                    cl_k = c[i + k, j]
                    if np.isfinite(cl_k) and (cl_k / buy_p - 1.0) <= sl:
                        nxt_o = o[i + k + 1, j]
                        exit_p = nxt_o if (np.isfinite(nxt_o) and nxt_o > 0) else cl_k
                        break
                if not (np.isfinite(exit_p) and exit_p > 0):
                    continue
                sell_p = exit_p * (1.0 - SLIPPAGE_ONE_WAY)
                net_r = ((sell_p * (1.0 - SELL_FEE - STOCK_TAX)) / (buy_p * (1.0 + BUY_FEE))) - 1.0
                raw_events.append({"bar_idx": i, "ticker": feat["cols"][j], "net_ret": float(net_r)})

        dedup_events = purge_overlapping_signals(raw_events, cooldown_bars=hold + 1)

        def _stat(evs):
            if not evs:
                return {"n": 0, "win_pct": 0.0, "pf": 0.0, "exp_pct": 0.0}
            arr = np.array([e["net_ret"] for e in evs], dtype=float)
            w, ls = arr[arr > 0], arr[arr <= 0]
            pf = float(w.sum() / abs(ls.sum())) if (len(ls) > 0 and abs(ls.sum()) > 1e-9) else 0.0
            return {
                "n": len(evs),
                "win_pct": round(float((arr > 0).mean() * 100.0), 1),
                "pf": round(pf, 2),
                "exp_pct": round(float(arr.mean() * 100.0), 2),
            }

        out[arch] = {
            "overlapping_duplicated": _stat(raw_events),
            "purged_independent": _stat(dedup_events),
            "duplicate_ratio_pct": round((1.0 - len(dedup_events) / max(1, len(raw_events))) * 100.0, 1),
        }
    return out


def main() -> None:
    t0 = time.time()
    panels, meta = load_or_build_10y_panel(universe_size=240, refresh=False)
    cal = panels["Close"].index
    start_idx = 130
    print(f"\n驗證資料區間：{cal[start_idx].strftime('%Y-%m-%d')} ～ {cal[-1].strftime('%Y-%m-%d')}（{len(cal) - start_idx} 交易日｜母體 {meta['universe_loaded']} 檔）")

    # =========================================================================
    # PART 1: 短線訊號「重疊重複抽樣」膨脹度審計
    # =========================================================================
    feat = precompute_short_term_features(panels, pit_top_k=150)
    overlap_audit = audit_overlapping_signal_inflation(feat, start_idx=start_idx)
    print("\n================ [審計 1] 每日重疊訊號 vs 非重疊去重獨立樣本（PIT Top 150, 10 年）================")
    for arch, st in overlap_audit.items():
        d0, d1 = st["overlapping_duplicated"], st["purged_independent"]
        print(
            f"  原型 {arch} | 重疊灌水: n={d0['n']:4d}, Win={d0['win_pct']:4.1f}%, PF={d0['pf']:.2f}, Exp={d0['exp_pct']:+.2f}% "
            f"|| 去重獨立: n={d1['n']:4d} (剔除重複 {st['duplicate_ratio_pct']:4.1f}%), Win={d1['win_pct']:4.1f}%, PF={d1['pf']:.2f}, Exp={d1['exp_pct']:+.2f}%"
        )

    # =========================================================================
    # PART 2: 短線停損／停利拉大實證（嚴格 T+1 開盤進出 + PIT Top 150 + CPCV/PBO + DSR）
    # =========================================================================
    # 先跑 2 個「舊版偏誤揭露對照組」，不納入正選參數搜索池
    bias_same_day = simulate_short_portfolio(
        ShortExitConfig("Bias_SameDayCloseSL", "對照｜舊版同日收盤停損前視偏誤(-7%)", sl_pct=-0.07, tp_pct=None, same_day_close_exit_bug=True),
        feat, start_idx=start_idx, use_pit=False,
    )
    bias_static_pool = simulate_short_portfolio(
        ShortExitConfig("Bias_StaticPool_v31", "對照｜靜態2026池未用PIT(-7%, 無停利)", sl_pct=-0.07, tp_pct=None),
        feat, start_idx=start_idx, use_pit=False,
    )

    short_configs = [
        ShortExitConfig("S0_OldLive_SL7_TP8_BE8", "舊實盤｜SL-7% / 硬停利+8% / 保本+8%→+2% / 7日", sl_pct=-0.07, tp_pct=0.08, hold_days=7, be_arm_pct=0.08, be_exit_pct=0.02),
        ShortExitConfig("S1_v31_SL7_NoTP", "舊研究v3.1｜SL-7% / 無硬停利 / 7日續榜", sl_pct=-0.07, tp_pct=None, hold_days=7),
        ShortExitConfig("S2_SL8_TP12_BE10", "拉大A｜SL-8% / 停利+12% / 保本+10%→+3% / 7日", sl_pct=-0.08, tp_pct=0.12, hold_days=7, be_arm_pct=0.10, be_exit_pct=0.03),
        ShortExitConfig("S3_SL85_TP14_Tr10_5", "拉大B｜SL-8.5% / 停利+14% / 移動停利+10%回撤5% / 7日", sl_pct=-0.085, tp_pct=0.14, hold_days=7, trail_arm_pct=0.10, trail_drop_pct=0.05),
        ShortExitConfig("S4_SL9_TP14_Tr10_5", "拉大C｜SL-9% / 停利+14% / 移動停利+10%回撤5% / 7日", sl_pct=-0.09, tp_pct=0.14, hold_days=7, trail_arm_pct=0.10, trail_drop_pct=0.05),
        ShortExitConfig("S5_SL9_TP15_BE10", "拉大D｜SL-9% / 停利+15% / 保本+10%→+2.5% / 7日", sl_pct=-0.09, tp_pct=0.15, hold_days=7, be_arm_pct=0.10, be_exit_pct=0.025),
        ShortExitConfig("S6_SL9_NoTP_Tr10_5", "拉大E｜SL-9% / 無硬頂 / 移動停利+10%回撤5% / 7日", sl_pct=-0.09, tp_pct=None, hold_days=7, trail_arm_pct=0.10, trail_drop_pct=0.05),
        ShortExitConfig("S7_SL9_NoTP_Tr12_5", "拉大F｜SL-9% / 無硬頂 / 移動停利+12%回撤5% / 7日", sl_pct=-0.09, tp_pct=None, hold_days=7, trail_arm_pct=0.12, trail_drop_pct=0.05),
        ShortExitConfig("S8_SL9_NoTP_Pure", "拉大G｜SL-9% / 無硬頂 / 純7日續榜", sl_pct=-0.09, tp_pct=None, hold_days=7),
        ShortExitConfig("S9_SL10_TP16_Tr12_6", "拉大H｜SL-10% / 停利+16% / 移動停利+12%回撤6% / 7日", sl_pct=-0.10, tp_pct=0.16, hold_days=7, trail_arm_pct=0.12, trail_drop_pct=0.06),
        ShortExitConfig("S10_SL9_TP15_Tr10_5_10D", "拉大I｜SL-9% / 停利+15% / 移動+10%回撤5% / 10日", sl_pct=-0.09, tp_pct=0.15, hold_days=10, trail_arm_pct=0.10, trail_drop_pct=0.05),
        ShortExitConfig("S11_SL10_NoTP_Tr12_6_10D", "拉大J｜SL-10% / 無硬頂 / 移動+12%回撤6% / 10日", sl_pct=-0.10, tp_pct=None, hold_days=10, trail_arm_pct=0.12, trail_drop_pct=0.06),
    ]

    print("\n================ [審計 2] 舊版前視／靜態池偏誤對照 vs 10 年 PIT 嚴格 T+1 開盤實測 ================")
    print(f"  [偏誤揭露] 同日收盤停損+靜態池 : CAGR {bias_same_day['cagr_pct']:+6.2f}% | MDD {bias_same_day['mdd_pct']:6.2f}% | Sh {bias_same_day['sharpe']:.2f} | PF {bias_same_day['trades']['pf']:.2f}")
    print(f"  [偏誤揭露] 靜態池(未用PIT)     : CAGR {bias_static_pool['cagr_pct']:+6.2f}% | MDD {bias_static_pool['mdd_pct']:6.2f}% | Sh {bias_static_pool['sharpe']:.2f} | PF {bias_static_pool['trades']['pf']:.2f}")
    print("  -------------------------------------------------------------------------------------------------")

    short_results = []
    short_dr_map: dict[str, pd.Series] = {}
    for cfg in short_configs:
        res = simulate_short_portfolio(cfg, feat, start_idx=start_idx, use_pit=True)
        short_dr_map[cfg.name] = res["daily_returns"]
        short_results.append(res)

    trial_sharpes = [r["sharpe"] for r in short_results]
    for r in short_results:
        r["dsr"] = deflated_sharpe_ratio(r["daily_returns"], n_trials=len(short_results), trial_sharpes_annual=trial_sharpes, rf_annual=RF_ANNUAL)
        r["bootstrap_ci95"] = block_bootstrap_ci(r["daily_returns"], block_size=10, n_boot=300, rf_annual=RF_ANNUAL)
        print(
            f"  {r['name']:<24} | CAGR {r['cagr_pct']:+6.2f}% | MDD {r['mdd_pct']:6.2f}% | Cal {r['calmar']:.2f} | "
            f"Sh {r['sharpe']:.2f} (DSR {r['dsr']['dsr_probability']:.2f}) | n={r['trades']['n']:4d}, Win {r['trades']['win_pct']:4.1f}%, PF {r['trades']['pf']:.2f}, Exp {r['trades']['exp_pct']:+.2f}% | exits={r['exit_reasons']}"
        )

    short_cpcv = compute_cpcv_pbo(short_dr_map, n_blocks=6, embargo_bars=10, rf_annual=RF_ANNUAL)
    print(f"\n  [短線 CPCV / PBO] 6 區塊 C(6,3)=20 切分（前後 10 日淨化帶）：PBO = {short_cpcv['pbo_pct']:.1f}% | 樣本內冠軍均 Sh {short_cpcv['mean_selected_is_sharpe']:.2f} → 樣本外均 Sh {short_cpcv['mean_selected_oos_sharpe']:.2f} | 勝出次數={short_cpcv['winner_counts']}")

    # Anchored Purged Walk-Forward（5 折，每折嚴格僅看過去訓練期挑參數，評估未見測試期）
    folds = make_purged_walk_forward_folds(len(cal), start_idx=start_idx, n_folds=5, min_train_bars=600, embargo_bars=10)
    wf_oos_parts = []
    wf_fold_logs = []
    dr_df = pd.DataFrame(short_dr_map)
    for f in folds:
        tr_dates = cal[f.train_start : f.train_end]
        te_dates = cal[f.test_start : f.test_end]
        tr_sub = dr_df.loc[dr_df.index.isin(tr_dates)]
        te_sub = dr_df.loc[dr_df.index.isin(te_dates)]
        tr_scores = {col: compute_annualized_sharpe(tr_sub[col], rf_annual=RF_ANNUAL) for col in dr_df.columns}
        best_col = max(tr_scores, key=tr_scores.get)
        oos_sr = compute_annualized_sharpe(te_sub[best_col], rf_annual=RF_ANNUAL)
        oos_ret = float((1.0 + te_sub[best_col]).prod() - 1.0) * 100.0
        wf_oos_parts.append(te_sub[best_col])
        wf_fold_logs.append({
            "fold": f.fold_id,
            "train": f"{tr_dates[0].strftime('%Y-%m-%d')}~{tr_dates[-1].strftime('%Y-%m-%d')}",
            "test": f"{te_dates[0].strftime('%Y-%m-%d')}~{te_dates[-1].strftime('%Y-%m-%d')}",
            "selected_on_train": best_col,
            "train_sharpe": round(tr_scores[best_col], 2),
            "oos_sharpe": round(oos_sr, 2),
            "oos_ret_pct": round(oos_ret, 2),
        })
    wf_stitched = pd.concat(wf_oos_parts)
    wf_eq = (1.0 + wf_stitched).cumprod() * INITIAL_CAPITAL
    wf_years = max(0.1, len(wf_stitched) / 252.0)
    wf_cagr = ((float(wf_eq.iloc[-1]) / INITIAL_CAPITAL) ** (1.0 / wf_years) - 1.0) * 100.0
    wf_mdd = float((wf_eq / wf_eq.cummax() - 1.0).min() * 100.0)
    wf_sharpe = compute_annualized_sharpe(wf_stitched, rf_annual=RF_ANNUAL)
    print(f"  [短線 Anchored Purged Walk-Forward 5 折串接 OOS] CAGR {wf_cagr:+.2f}% | MDD {wf_mdd:.2f}% | Sharpe {wf_sharpe:.2f}")
    for fl in wf_fold_logs:
        print(f"     Fold {fl['fold']} ({fl['test']}): 訓練期選出 {fl['selected_on_train']} (IS Sh {fl['train_sharpe']:.2f}) → OOS Ret {fl['oos_ret_pct']:+.1f}%, OOS Sh {fl['oos_sharpe']:.2f}")

    # =========================================================================
    # PART 3: 長線雙引擎 v4.4 — 10 年 PIT Top 120 × 6 換股日交錯 + CPCV/PBO + DSR
    # =========================================================================
    print("\n================ [審計 3] 長線雙引擎 10 年 PIT Top 120 動態入池（6 換股日交錯 + CPCV/PBO）================")
    ind_lt = ra.precompute_ledger_indicators(panels)
    lt_variants = [
        ra.LedgerConfig("LT0_0050_BH", "0050 買進持有（10年基準）", buy_and_hold_0050=True),
        ra.LedgerConfig("LT1_v40_NoBuf_NoHyst", "v4.0 純動能無緩衝無遲滯", top_n=4, rank_buffer_n=4, r2_weight=0.0, switch_hyst_pct=0.0, dynamic_top_k=120),
        ra.LedgerConfig("LT2_v43_R2_RB8_NoHyst", "v4.3 品質動能R² + RB8（無遲滯）", top_n=4, rank_buffer_n=8, r2_weight=0.25, switch_hyst_pct=0.0, dynamic_top_k=120),
        ra.LedgerConfig("LT3_v44_R2_RB10_Hyst15", "v4.4 現行實盤（R² 25% + RB10 + ±1.5%遲滯）", top_n=4, rank_buffer_n=10, r2_weight=0.25, switch_hyst_pct=0.015, dynamic_top_k=120),
        ra.LedgerConfig("LT4_R2_RB10_Hyst20", "變體A（R² 25% + RB10 + ±2.0%遲滯）", top_n=4, rank_buffer_n=10, r2_weight=0.25, switch_hyst_pct=0.020, dynamic_top_k=120),
        ra.LedgerConfig("LT5_R2_RB12_Hyst15", "變體B（R² 25% + RB12 + ±1.5%遲滯）", top_n=4, rank_buffer_n=12, r2_weight=0.25, switch_hyst_pct=0.015, dynamic_top_k=120),
        ra.LedgerConfig("LT6_Skip5_R2_RB10_H15", "變體C（剔除近5日短線反轉 + R² + RB10 + ±1.5%）", top_n=4, rank_buffer_n=10, skip_recent_days=5, r2_weight=0.25, switch_hyst_pct=0.015, dynamic_top_k=120),
    ]
    lt_results = []
    lt_dr_map: dict[str, pd.Series] = {}
    for cfg in lt_variants:
        tr = ra.evaluate_tranched_variant(cfg, panels, ind_lt, start_idx=start_idx)
        eq = tr["equity_series"]
        dr = eq.pct_change().dropna()
        lt_dr_map[cfg.name] = dr
        lt_results.append({
            "name": tr["name"],
            "label_zh": tr["label_zh"],
            "cagr_mean": tr["cagr_mean"],
            "cagr_std": tr["cagr_std"],
            "cagr_min": tr["cagr_min"],
            "mdd_mean": tr["mdd_mean"],
            "mdd_worst": tr["mdd_worst"],
            "sharpe_mean": tr["sharpe_mean"],
            "calmar_mean": tr["calmar_mean"],
            "fee_drag_mean_pct": tr["fee_drag_mean_pct"],
            "avg_exposure_pct": tr["avg_exposure_pct"],
            "daily_returns": dr,
        })

    lt_trial_sharpes = [r["sharpe_mean"] for r in lt_results]
    for r in lt_results:
        r["dsr"] = deflated_sharpe_ratio(r["daily_returns"], n_trials=len(lt_results), trial_sharpes_annual=lt_trial_sharpes, rf_annual=RF_ANNUAL)
        print(
            f"  {r['name']:<24} | 6日均CAGR {r['cagr_mean']:+6.2f}%±{r['cagr_std']:.2f}% (最差 {r['cagr_min']:+.1f}%) | "
            f"均MDD {r['mdd_mean']:6.2f}% (最差 {r['mdd_worst']:.1f}%) | Sh {r['sharpe_mean']:.2f} (DSR {r['dsr']['dsr_probability']:.2f}) | Cal {r['calmar_mean']:.2f} | 摩擦 {r['fee_drag_mean_pct']:.1f}%"
        )

    lt_active_drs = {k: v for k, v in lt_dr_map.items() if k != "LT0_0050_BH"}
    lt_cpcv = compute_cpcv_pbo(lt_active_drs, n_blocks=6, embargo_bars=15, rf_annual=RF_ANNUAL)
    print(f"\n  [長線 CPCV / PBO] 6 區塊 C(6,3)=20 切分（前後 15 日淨化帶）：PBO = {lt_cpcv['pbo_pct']:.1f}% | IS 冠軍均 Sh {lt_cpcv['mean_selected_is_sharpe']:.2f} → OOS 均 Sh {lt_cpcv['mean_selected_oos_sharpe']:.2f} | 勝出次數={lt_cpcv['winner_counts']}")

    # 輸出精簡報告（移除 Series 物件以便 JSON 序列化）
    def _clean(items: list[dict]) -> list[dict]:
        return [{k: v for k, v in it.items() if k not in ("daily_returns", "equity_series")} for it in items]

    report = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "data_meta": meta,
        "overlap_audit": overlap_audit,
        "bias_comparison": {
            "same_day_close_sl_static_pool": _clean([bias_same_day])[0],
            "static_pool_no_pit": _clean([bias_static_pool])[0],
        },
        "short_term_10y_pit": _clean(short_results),
        "short_term_cpcv_pbo": short_cpcv,
        "short_term_walk_forward_oos": {
            "stitched_cagr_pct": round(wf_cagr, 2),
            "stitched_mdd_pct": round(wf_mdd, 2),
            "stitched_sharpe": round(wf_sharpe, 2),
            "folds": wf_fold_logs,
        },
        "long_term_10y_pit": _clean(lt_results),
        "long_term_cpcv_pbo": lt_cpcv,
    }
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ 完整 10 年期實證驗證報告已寫出：{OUT_REPORT.name}（總耗時 {time.time() - t0:.1f} 秒）")


if __name__ == "__main__":
    main()
