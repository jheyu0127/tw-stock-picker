"""長短線實盤模型（短線 v4.0 ＋ 長線 v4.5）10 年期 PIT 去重複／CPCV／Walk-Forward 精簡驗證器（model_validation_v5.py）。

以單次快取 10 年寬母體雙軌 OHLCV，嚴格執行 T+1 開盤進出、0.20% 單邊滑價、法定全額稅費與 PIT 動態流動性入池，
輸出短線（舊實盤 vs v4.0 放寬停損利）與長線（0050 vs v4.4 vs v4.5 Skip-5）完整驗證報告。
"""
from __future__ import annotations

import datetime
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from urllib.parse import quote

import numpy as np
import pandas as pd

import free_tw_all_picker as picker
import robustness_audit as ra
from core.config import BASE_DIR, CACHE_DIR
from core.http import YF_SESSION
from core.validation import (
    block_bootstrap_ci,
    compute_annualized_sharpe,
    compute_cpcv_pbo,
    deflated_sharpe_ratio,
    make_purged_walk_forward_folds,
    sanitize_corporate_action_splits,
)

OUT_REPORT = BASE_DIR / "model_validation_v5_report.json"
INITIAL_CAPITAL = 100000.0
TARGET_SLOTS = 4
BUY_FEE = SELL_FEE = 0.001425
MIN_FEE_TWD = 1.0
STOCK_TAX = 0.003
SLIPPAGE_ONE_WAY = 0.0020
GAP_ABORT_PCT = 0.030
MIN_AVG_VAL_20 = 150_000_000.0
MAX_PAIR_CORR = 0.70
RF_ANNUAL = 0.015


def fetch_yahoo_full_dual_ohlcv(ticker: str, period: str = "10y", retries: int = 3) -> pd.DataFrame:
    """抓取 Yahoo v8 完整 OHLCV（還原價＋原始價），嚴禁以 Close 回填缺失 Open。"""
    enc = quote(ticker, safe="")
    urls = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?range={period}&interval=1d",
        f"https://query2.finance.yahoo.com/v8/finance/chart/{enc}?range={period}&interval=1d",
    ]
    for att in range(retries):
        try:
            resp = YF_SESSION.get(urls[att % 2], timeout=15)
            if resp.status_code != 200:
                time.sleep(0.3)
                continue
            results = resp.json().get("chart", {}).get("result")
            if not results or not results[0].get("timestamp"):
                return pd.DataFrame()
            res = results[0]
            q = (res.get("indicators", {}).get("quote") or [{}])[0]
            raw_c = pd.to_numeric(q.get("close"), errors="coerce")
            if raw_c is None or len(raw_c) == 0:
                return pd.DataFrame()
            adj_list = res.get("indicators", {}).get("adjclose") or []
            adj_raw = adj_list[0].get("adjclose") if adj_list else None
            adj_c = pd.to_numeric(adj_raw, errors="coerce") if (adj_raw and any(x is not None for x in adj_raw)) else raw_c.copy()
            ratio = np.where((raw_c > 0) & np.isfinite(raw_c) & np.isfinite(adj_c), adj_c / raw_c, 1.0)
            tz_name = res.get("meta", {}).get("exchangeTimezoneName", "Asia/Taipei")
            idx = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz_name).normalize().tz_localize(None)
            raw_o = pd.to_numeric(q.get("open"), errors="coerce")
            df = pd.DataFrame(
                {
                    "Open": raw_o * ratio,
                    "High": pd.to_numeric(q.get("high"), errors="coerce") * ratio,
                    "Low": pd.to_numeric(q.get("low"), errors="coerce") * ratio,
                    "Close": adj_c,
                    "RawOpen": raw_o,
                    "RawClose": raw_c,
                    "Volume": pd.to_numeric(q.get("volume"), errors="coerce"),
                },
                index=idx,
            ).dropna(subset=["Close"])
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if not df.empty:
                return df
        except Exception:
            if att < retries - 1:
                time.sleep(0.4)
    return pd.DataFrame()


def load_or_build_10y_panel(universe_size: int = 240, refresh: bool = False) -> tuple[dict[str, pd.DataFrame], dict]:
    """建立或載入 10 年期寬母體完整雙軌 OHLCV 快取。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_pkl = CACHE_DIR / f"clean_full_ohlcv_10y_n{universe_size}.pkl"
    cache_meta = CACHE_DIR / f"clean_full_ohlcv_10y_n{universe_size}.json"
    if not refresh and cache_pkl.exists() and cache_meta.exists():
        return pd.read_pickle(cache_pkl), json.loads(cache_meta.read_text(encoding="utf-8"))

    picker.load_dotenv_file()
    all_df = picker.load_market_data()["all_stocks"]
    by_mcap = all_df.sort_values("MarketCapBillion", ascending=False).head(int(universe_size * 0.7))
    rem = all_df[~all_df["Code"].isin(by_mcap["Code"])].sort_values("TradeValue", ascending=False).head(universe_size - len(by_mcap))
    top_df = pd.concat([by_mcap, rem], ignore_index=True).drop_duplicates(subset=["Code"]).head(universe_size)
    tickers = ["0050.TW"] + [f"{r['Code']}{r['Suffix']}" for _, r in top_df.iterrows()]

    raw_map: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(fetch_yahoo_full_dual_ohlcv, tk, "10y", 3): tk for tk in tickers}
        for fut in as_completed(futs):
            tk = futs[fut]
            try:
                df = fut.result()
                if not df.empty:
                    raw_map[tk] = df
            except Exception:
                continue
    if "0050.TW" not in raw_map:
        raise RuntimeError("無法取得 0050.TW 歷史資料！")

    cal = raw_map["0050.TW"].index
    fields = ("Open", "High", "Low", "Close", "RawOpen", "RawClose", "Volume")
    aligned = {f: {tk: df[f] for tk, df in raw_map.items() if len(df) >= 160} for f in fields}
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
    panels, fixes = sanitize_corporate_action_splits(panels)
    meta = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "universe_loaded": int(panels["Close"].shape[1] - 1),
        "start_date": cal[0].strftime("%Y-%m-%d"),
        "end_date": cal[-1].strftime("%Y-%m-%d"),
        "split_fixes_count": len(fixes),
    }
    pd.to_pickle(panels, cache_pkl)
    cache_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return panels, meta


@dataclass(frozen=True)
class ShortCfg:
    name: str
    archs: tuple[str, ...]
    sl_pct: float
    tp_pct: float | None
    hold_days: int
    trail_arm: float | None = None
    trail_drop: float | None = None
    rollover_n: int = 4
    bear_exit: bool = False


def build_short_features(panels: dict[str, pd.DataFrame], pit_k: int = 150) -> dict:
    c_df, o_df, h_df, l_df = panels["Close"], panels["Open"], panels["High"], panels["Low"]
    rc_df, ro_df, v_df, tv_df = panels["RawClose"], panels["RawOpen"], panels["Volume"], panels["Turnover"]
    dates, cols = c_df.index, list(c_df.columns)
    sat = np.array([tk != "0050.TW" for tk in cols], dtype=bool)
    c, o, rc, ro, v = (x.to_numpy(dtype=float) for x in (c_df, o_df, rc_df, ro_df, v_df))
    ret1_df = c_df.pct_change()
    ret1 = ret1_df.to_numpy(dtype=float)
    unb = (ret1_df.abs() > 0.115).rolling(20, min_periods=1).max().fillna(0.0).to_numpy(dtype=float) > 0.5

    ma10_p = c_df.rolling(10).mean().shift(1).to_numpy(dtype=float)
    ma20, ma60 = c_df.rolling(20).mean().to_numpy(dtype=float), c_df.rolling(60).mean().to_numpy(dtype=float)
    av20, av60 = tv_df.rolling(20).mean().to_numpy(dtype=float), tv_df.rolling(60).mean().to_numpy(dtype=float)
    vol20 = v_df.rolling(20).mean().to_numpy(dtype=float)
    ret5 = (c_df / c_df.shift(5) - 1.0).to_numpy(dtype=float)
    m60 = (c_df / c_df.shift(60) - 1.0).to_numpy(dtype=float)
    m120 = (c_df / c_df.shift(120) - 1.0).to_numpy(dtype=float)
    c_s5 = c_df.shift(5)
    m60_s5 = (c_s5 / c_df.shift(65) - 1.0).to_numpy(dtype=float)
    m120_s5 = (c_s5 / c_df.shift(125) - 1.0).to_numpy(dtype=float)
    b20, b60 = (c_df / c_df.rolling(20).mean() - 1.0).to_numpy(dtype=float), (c_df / c_df.rolling(60).mean() - 1.0).to_numpy(dtype=float)
    h20_p, l_p = h_df.rolling(20).max().shift(1).to_numpy(dtype=float), l_df.shift(1).to_numpy(dtype=float)
    r2_60 = np.nan_to_num(ra.compute_rolling_r2_60(np.log(c_df.where(c_df > 0))).to_numpy(dtype=float), nan=0.0)
    vol60 = (ret1_df.rolling(60).std() * np.sqrt(252.0)).to_numpy(dtype=float)
    rs60 = m60 - (c_df["0050.TW"] / c_df["0050.TW"].shift(60) - 1.0).to_numpy(dtype=float)[:, None]

    with np.errstate(divide="ignore", invalid="ignore"):
        vr = np.where(vol20 > 0, v / vol20, 0.0)
        elig = sat[None, :] & (~unb) & np.isfinite(c) & np.isfinite(o) & np.isfinite(rc) & (rc >= 20) & (rc <= 1500) & (av20 >= MIN_AVG_VAL_20) & np.isfinite(ma20) & np.isfinite(ma60) & np.isfinite(m60) & (ret1 >= -0.085) & (ret1 <= 0.085)
        qm_raw = (0.65 * m60 + 0.35 * np.where(np.isfinite(m120), m120, m60)) * (0.75 + 0.25 * r2_60)
        qm_s5 = (0.60 * m60_s5 + 0.40 * np.where(np.isfinite(m120_s5), m120_s5, m60_s5)) * (0.75 + 0.25 * r2_60)
        ra_mom = qm_s5 / np.clip(np.where(np.isfinite(vol60), vol60, 0.45), 0.18, 1.20)
        masks = {
            "B": elig & (c > ma20) & (ma20 > ma60) & (m60 > 0.20) & (c > h20_p) & (vr >= 1.8) & (ret1 >= 0.02) & (b60 <= 0.25),
            "C": elig & (c > ma20) & (ma20 > ma60) & (m60 > 0.20) & (l_p <= ma10_p) & (c > o) & (ret1 >= 0.015) & (ret1 <= 0.07) & (b60 <= 0.22),
            "M": elig & (c > ma20) & (ma20 > ma60) & (m60 > 0.0),
            "W2": elig & (c > ma20) & (ma20 > ma60) & (m60_s5 > 0.10) & (rs60 > 0) & (ret5 <= 0.01) & (ret5 >= -0.08) & (b60 <= 0.25) & (b20 <= 0.06),
            "M2": elig & (c > ma20) & (ma20 > ma60) & (m60_s5 > 0.05) & (rs60 > 0) & (b60 <= 0.28) & (b20 <= 0.10),
        }
        scores = {
            "B": 100.0 + m60 * 45.0 + vr * 4.5,
            "C": 96.0 + m60 * 45.0 + r2_60 * 10.0,
            "M": 75.0 + qm_raw * 85.0,
            "W2": 95.0 + ra_mom * 35.0,
            "M2": 80.0 + ra_mom * 40.0,
        }

    pit = np.zeros(c.shape, dtype=bool)
    for i in range(60, len(dates)):
        rv = np.where(sat & np.isfinite(av60[i]), av60[i], -1.0)
        pit[i, np.argpartition(rv, -min(pit_k, int((rv > 0).sum())))[-min(pit_k, int((rv > 0).sum())):]] = True

    c0 = c_df["0050.TW"]
    p0, m20_0, m60_0 = c0.to_numpy(dtype=float), c0.rolling(20).mean().to_numpy(dtype=float), c0.rolling(60).mean().to_numpy(dtype=float)
    vol10_0 = (np.log(c0 / c0.shift(1)).rolling(10).std() * np.sqrt(252.0) * 100.0).to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        gate = np.isfinite(p0) & np.isfinite(m60_0) & (p0 >= m60_0) & (~(vol10_0 >= 25.0))
        defense = (p0 < m20_0) | (vol10_0 >= 18.0)
        bear = np.isfinite(p0) & np.isfinite(m60_0) & (p0 < m60_0 * 0.985)
    return {"dates": dates, "cols": cols, "c": c, "o": o, "ro": ro, "v": v, "ret1": ret1, "masks": masks, "scores": scores, "pit": pit, "gate": gate, "defense": defense, "bear": bear}


def sim_short(cfg: ShortCfg, feat: dict, start_idx: int = 130) -> dict:
    dates, c, o, ro, v, ret1 = feat["dates"], feat["c"], feat["o"], feat["ro"], feat["v"], feat["ret1"]
    n_days = len(dates)
    cash, pos_map, pend_in, pend_out, trs = INITIAL_CAPITAL, {}, [], {}, []
    eq = np.full(n_days - start_idx, np.nan, dtype=float)

    def _corr_hi(jc: int, chosen: list[int], di: int) -> bool:
        s0 = max(0, di - 59)
        x = ret1[s0 : di + 1, jc]
        for j0 in chosen:
            y = ret1[s0 : di + 1, j0]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 20:
                xm, ym = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
                dn = np.sqrt((xm * xm).sum() * (ym * ym).sum())
                if dn > 1e-12 and float((xm * ym).sum() / dn) > MAX_PAIR_CORR:
                    return True
        return False

    for i in range(start_idx, n_days):
        for j, rsn in list(pend_out.items()):
            if j not in pos_map:
                pend_out.pop(j, None)
                continue
            op = o[i, j]
            if not (np.isfinite(op) and op > 0 and v[i, j] > 0):
                continue
            p = pos_map.pop(j)
            pend_out.pop(j, None)
            gross = p["units"] * float(op) * (1.0 - SLIPPAGE_ONE_WAY)
            net = max(0.0, gross - max(MIN_FEE_TWD, gross * SELL_FEE) - gross * STOCK_TAX)
            cash += net
            trs.append((net / p["cost"]) - 1.0)

        for j, mult in pend_in:
            if len(pos_map) >= TARGET_SLOTS or j in pos_map:
                continue
            op, opr, pc = o[i, j], ro[i, j], c[i - 1, j]
            if not (np.isfinite(op) and op > 0 and np.isfinite(pc) and pc > 0 and v[i, j] > 0) or (op / pc - 1.0) > GAP_ABORT_PCT:
                continue
            cur_eq = cash + sum(p["units"] * float(o[i, jj] if np.isfinite(o[i, jj]) else c[i - 1, jj]) for jj, p in pos_map.items())
            bud = min((cur_eq / TARGET_SLOTS) * mult, cash * 0.995)
            if bud < 3000.0:
                continue
            buy_a = float(op) * (1.0 + SLIPPAGE_ONE_WAY)
            if np.isfinite(opr) and opr > 0:
                buy_r = float(opr) * (1.0 + SLIPPAGE_ONE_WAY)
                n_sh = int(max(0.0, bud - max(MIN_FEE_TWD, bud * BUY_FEE)) // buy_r)
                if n_sh <= 0:
                    continue
                gs = n_sh * buy_r
                fee = max(MIN_FEE_TWD, gs * BUY_FEE)
                while n_sh > 0 and (gs + fee) > cash:
                    n_sh -= 1
                    gs, fee = n_sh * buy_r, max(MIN_FEE_TWD, n_sh * buy_r * BUY_FEE)
                if n_sh <= 0:
                    continue
                units, spend = gs / buy_a, gs + fee
            else:
                fee = max(MIN_FEE_TWD, bud * BUY_FEE)
                units, spend = (bud - fee) / buy_a, bud
            cash -= spend
            pos_map[j] = {"roll": i, "ent": buy_a, "peak": buy_a, "units": units, "cost": spend}
        pend_in = []

        cands, roll_set = [], set()
        if feat["gate"][i] and i < n_days - 1:
            seen = set()
            for tr, a in enumerate(cfg.archs):
                for j in np.flatnonzero(feat["masks"][a][i] & feat["pit"][i]):
                    jj = int(j)
                    if jj not in seen:
                        seen.add(jj)
                        cands.append((-tr, float(feat["scores"][a][i, jj]), jj))
            cands.sort(reverse=True)
            roll_set = {x[2] for x in cands[: cfg.rollover_n]}

        pval = 0.0
        for j, p in pos_map.items():
            px = c[i, j]
            if not (np.isfinite(px) and px > 0):
                continue
            pxf = float(px)
            pval += p["units"] * pxf
            p["peak"] = max(p["peak"], pxf)
            ret = pxf / p["ent"] - 1.0
            if ret <= cfg.sl_pct:
                pend_out[j] = "SL"
            elif cfg.bear_exit and feat["bear"][i]:
                pend_out[j] = "BEAR"
            elif cfg.tp_pct is not None and ret >= cfg.tp_pct:
                pend_out[j] = "TP"
            elif cfg.trail_arm and cfg.trail_drop and (p["peak"] / p["ent"] - 1.0) >= cfg.trail_arm and (pxf / p["peak"] - 1.0) <= -cfg.trail_drop:
                pend_out[j] = "TRAIL"
            elif (i - p["roll"] + 1) >= cfg.hold_days:
                if j in roll_set and feat["gate"][i]:
                    p["roll"] = i
                else:
                    pend_out[j] = "TIME"
        eq[i - start_idx] = cash + pval

        if feat["gate"][i] and i < n_days - 1:
            stay = [j for j in pos_map if j not in pend_out]
            free = TARGET_SLOTS - len(stay)
            mult = 0.50 if feat["defense"][i] else 1.00
            for _, _, jj in cands:
                if len(pend_in) >= free:
                    break
                if jj not in pos_map and not _corr_hi(jj, stay + [x[0] for x in pend_in], i):
                    pend_in.append((jj, mult))

    eq_s = pd.Series(eq, index=dates[start_idx:], name=cfg.name)
    dr = eq_s.pct_change().dropna()
    yrs = max(0.1, (eq_s.index[-1] - eq_s.index[0]).days / 365.25)
    cagr = ((float(eq_s.iloc[-1]) / INITIAL_CAPITAL) ** (1.0 / yrs) - 1.0) * 100.0
    mdd = float((eq_s / eq_s.cummax() - 1.0).min() * 100.0)
    arr = np.asarray(trs, dtype=float)
    w, ls = arr[arr > 0], arr[arr <= 0]
    pf = float(w.sum() / abs(ls.sum())) if len(ls) and abs(ls.sum()) > 1e-9 else 0.0
    return {
        "name": cfg.name,
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe": round(compute_annualized_sharpe(dr, RF_ANNUAL), 2),
        "trades": len(trs),
        "pf": round(pf, 2),
        "exp_pct": round(float(arr.mean() * 100.0), 2) if len(arr) else 0.0,
        "ci95": block_bootstrap_ci(dr, block_size=10, n_boot=250, rf_annual=RF_ANNUAL),
        "daily_returns": dr,
    }


def main() -> None:
    t0 = time.time()
    panels, meta = load_or_build_10y_panel(universe_size=240, refresh=False)
    feat = build_short_features(panels, pit_k=150)

    short_cfgs = [
        ShortCfg("ST_OldLive_SL7_TP8_7D", ("B", "C", "M"), -0.07, 0.08, 7),
        ShortCfg("ST_v40_W2M2_SL9_Tr12_6_10D", ("W2", "M2"), -0.09, None, 10, 0.12, 0.06, 10, True),
        ShortCfg("ST_v40_W2M2_SL10_Tr12_6_10D", ("W2", "M2"), -0.10, None, 10, 0.12, 0.06, 10, True),
    ]
    st_res = [sim_short(c, feat) for c in short_cfgs]
    st_cpcv = compute_cpcv_pbo({r["name"]: r["daily_returns"] for r in st_res}, n_blocks=6, embargo_bars=10, rf_annual=RF_ANNUAL)

    ind_lt = ra.precompute_ledger_indicators(panels)
    lt_cfgs = [
        ra.LedgerConfig("LT_0050_BH", "0050 買進持有", buy_and_hold_0050=True),
        ra.LedgerConfig("LT_v44_NoSkip", "長線 v4.4", top_n=4, rank_buffer_n=10, r2_weight=0.25, switch_hyst_pct=0.015, dynamic_top_k=120),
        ra.LedgerConfig("LT_v45_Skip5", "長線 v4.5 (Skip-5)", top_n=4, rank_buffer_n=10, skip_recent_days=5, r2_weight=0.25, switch_hyst_pct=0.015, dynamic_top_k=120),
    ]
    lt_res = []
    for cfg in lt_cfgs:
        tr = ra.evaluate_tranched_variant(cfg, panels, ind_lt, start_idx=130)
        dr = tr["equity_series"].pct_change().dropna()
        lt_res.append({
            "name": tr["name"], "cagr_mean": tr["cagr_mean"], "cagr_std": tr["cagr_std"],
            "mdd_mean": tr["mdd_mean"], "sharpe_mean": tr["sharpe_mean"], "calmar_mean": tr["calmar_mean"],
            "dsr": deflated_sharpe_ratio(dr, n_trials=len(lt_cfgs), rf_annual=RF_ANNUAL),
        })

    for r in st_res:
        print(f"  {r['name']:<28} | CAGR {r['cagr_pct']:+6.2f}% | MDD {r['mdd_pct']:6.2f}% | Sh {r['sharpe']:.2f} | PF {r['pf']:.2f} | Exp {r['exp_pct']:+.2f}%")
    for r in lt_res:
        print(f"  {r['name']:<28} | CAGR {r['cagr_mean']:+6.2f}%±{r['cagr_std']:.2f}% | MDD {r['mdd_mean']:6.2f}% | Sh {r['sharpe_mean']:.2f} (DSR {r['dsr']['dsr_probability']:.2f})")

    OUT_REPORT.write_text(
        json.dumps(
            {
                "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_sec": round(time.time() - t0, 1),
                "data_meta": meta,
                "short_term": [{k: v for k, v in r.items() if k != "daily_returns"} for r in st_res],
                "short_cpcv": st_cpcv,
                "long_term": lt_res,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"✅ 精簡 10 年驗證完成（耗時 {time.time() - t0:.1f} 秒）")


if __name__ == "__main__":
    main()
