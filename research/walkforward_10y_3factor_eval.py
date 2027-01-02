"""Step 2 & Step 3：10 年期空頭動態入池壓力測試 ＋ FinMind 月營收/投信三因子 Walk-Forward 樣本外檢定。

執行內容：
  [Step 2] 下載上市櫃 ~320 檔（市值＋成交額混合母體，涵蓋沒落傳產／塑化／面板／航運／中小型股）近 10 年（2016-12～2026-12）
           雙軌日 K，強制於每個歷史換股日僅取「當下近 60 日真實成交額前 120 大」動態入池（消滅未來視角選池），
           並完整拆解 2018 貿易戰空頭、2020 疫情熔斷、2022 全年升息熊市與逐年表現。
  [Step 3] 透過 FinMind 免費 API 快取歷史月營收（嚴格鎖定「次月 12 日起才可見」零財報前視），
           接合本地 4 年籌碼快取（finmind_chips_4y_n120.pkl），以 6 個換股日交錯平均（Tranched）
           對照 In-Sample（~2024）與純 Out-of-Sample（2025~2026），實證檢驗實盤 45% 動能 + 35% 營收 + 20% 投信 + 融資濾網。

使用方式：
  .\.venv\Scripts\python.exe -u walkforward_10y_3factor_eval.py
"""

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import datetime
import json
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import free_tw_all_picker as picker
import robustness_audit as ra

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "backtest_cache"
REV_CACHE_FILE = CACHE_DIR / "finmind_month_rev_10y.pkl"
CHIP_CACHE_4Y = CACHE_DIR / "finmind_chips_4y_n120.pkl"
OUT_JSON = BASE_DIR / "walkforward_10y_3factor_report.json"


def fetch_or_load_monthly_revenue(tickers: list[str], cal: pd.DatetimeIndex, refresh: bool = False) -> pd.DataFrame:
    """下載（或增量補齊）FinMind 歷史月營收，並以嚴格「次月 12 日收盤可見」轉換為日頻 RevSustained 矩陣"""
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
        if tk == "0050.TW":
            continue
        code = tk.split(".")[0]
        code_to_tks.setdefault(code, []).append(tk)

    missing_codes = [c for c in code_to_tks if c not in raw_dict]
    if missing_codes and token:
        print(f"正在從 FinMind 下載 {len(missing_codes)} 檔歷史月營收（2015-01 起，單檔僅 1 次請求，永久快取）...")
        sess = requests.Session()
        headers = {"Authorization": f"Bearer {token}"}
        quota_hit = False

        def _fetch_one(code: str) -> tuple[str, list[dict] | None]:
            params = {
                "dataset": "TaiwanStockMonthRevenue",
                "data_id": code,
                "start_date": "2015-01-01",
            }
            for att in range(3):
                try:
                    r = sess.get(picker.FINMIND_API_URL, headers=headers, params=params, timeout=20)
                    if r.status_code == 200:
                        j = r.json()
                        if j.get("msg") == "success":
                            return code, j.get("data") or []
                    elif r.status_code == 402:
                        return code, None
                except Exception:
                    pass
                time.sleep(0.5 * (att + 1))
            return code, []

        t0 = time.time()
        fetched = 0
        with ThreadPoolExecutor(max_workers=5) as pool:
            futs = [pool.submit(_fetch_one, c) for c in missing_codes]
            for fut in as_completed(futs):
                c, rows = fut.result()
                if rows is None:
                    quota_hit = True
                    continue
                raw_dict[c] = rows
                fetched += 1
        with open(raw_store_path, "wb") as f:
            pickle.dump(raw_dict, f)
        msg_q = "（部分觸及每小時額度上限，已安全保存）" if quota_hit else ""
        print(f"月營收下載完成：新增 {fetched} 檔，快取共 {len(raw_dict)} 檔（耗時 {time.time() - t0:.1f} 秒）{msg_q}")

    # 嚴格零前視對齊：計算當月 YoY (60%) + 累計 YTD YoY (40%)，且統一鎖定於「次月 12 日（含 create_time 較晚者）」才生效
    rev_panel = pd.DataFrame(np.nan, index=cal, columns=tickers, dtype=float)

    for code, tk_list in code_to_tks.items():
        rows = raw_dict.get(code)
        if not rows:
            continue
        ym_rev: dict[tuple[int, int], float] = {}
        ym_avail: dict[tuple[int, int], pd.Timestamp] = {}
        for r in rows:
            try:
                y = int(r["revenue_year"])
                m = int(r["revenue_month"])
                val = float(r["revenue"])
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
                    # 防止歷史回補 create_time 為多年後批次匯入時間：若超過法定日 20 天以上視為回補戳記，採法定次月 12 日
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

            # 累計 1..m 月營收 YoY
            cur_ytd_list = [ym_rev.get((y, k)) for k in range(1, m + 1)]
            prev_ytd_list = [ym_rev.get((y - 1, k)) for k in range(1, m + 1)]
            if all(v is not None for v in cur_ytd_list) and all(v is not None for v in prev_ytd_list) and sum(prev_ytd_list) > 0:
                cum_yoy = (sum(cur_ytd_list) / sum(prev_ytd_list) - 1.0) * 100.0
                sustained = 0.60 * rev_yoy + 0.40 * cum_yoy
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


def calc_subperiod_stats(eq: pd.Series, start_s: str, end_s: str, rf_annual: float = ra.RF_ANNUAL) -> dict:
    sub = eq.loc[start_s:end_s].dropna()
    if len(sub) < 10:
        return {}
    years = max(0.05, (sub.index[-1] - sub.index[0]).days / 365.25)
    ret_pct = (float(sub.iloc[-1]) / float(sub.iloc[0]) - 1.0) * 100.0
    cagr_pct = ((float(sub.iloc[-1]) / float(sub.iloc[0])) ** (1.0 / years) - 1.0) * 100.0
    mdd_pct = float((sub / sub.cummax() - 1.0).min() * 100.0)
    dr = sub.pct_change().dropna()
    rf_d = rf_annual / 252.0
    sharpe = (float((dr - rf_d).mean()) * 252.0) / (float(dr.std()) * np.sqrt(252.0)) if (len(dr) > 2 and dr.std() > 0) else 0.0
    return {
        "ret_pct": round(ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "mdd_pct": round(mdd_pct, 2),
        "sharpe": round(sharpe, 2),
    }


def main():
    report: dict = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # =========================================================================
    # STEP 3 先抓 5y 120 檔的月營收（確保與 finmind_chips_4y_n120.pkl 100% 覆蓋），再擴展至 10y 320 檔
    # =========================================================================
    panels_5y, _ = ra.load_or_build_clean_panels(universe_size=120, period="5y", refresh=False)
    cal_5y = panels_5y["Close"].index
    tks_5y = list(panels_5y["Close"].columns)
    rev_5y = fetch_or_load_monthly_revenue(tks_5y, cal_5y, refresh=False)

    with open(CHIP_CACHE_4Y, "rb") as f:
        chips_4y = pickle.load(f)
    it_5d = chips_4y["it_ratio_5d"].reindex(index=cal_5y, columns=tks_5y)
    mg_10d = chips_4y["margin_10d_pct"].reindex(index=cal_5y, columns=tks_5y)

    ind_5y = ra.precompute_ledger_indicators(
        panels_5y,
        extra_factors={
            "rev_sustained": rev_5y,
            "it_ratio_5d": it_5d,
            "margin_10d_pct": mg_10d,
        },
    )

    # 對齊籌碼有效起點（2022-10-03 起 4 大因子全部到位）
    start_3f_idx = int(np.searchsorted(cal_5y, pd.Timestamp("2022-10-03")))
    start_3f_idx = max(130, start_3f_idx)
    split_oos_idx = int(np.searchsorted(cal_5y, pd.Timestamp("2025-01-01")))

    bt3_start = cal_5y[start_3f_idx].strftime("%Y-%m-%d")
    bt3_end = cal_5y[-1].strftime("%Y-%m-%d")
    print(f"\n================ Step 3：實盤三因子（動能＋月營收＋投信＋融資濾網）Walk-Forward 檢定（{bt3_start} ～ {bt3_end}）================")
    print("（6 個換股日交錯平均｜零股真實帳本｜In-Sample: 2022-10~2024-12  vs  Pure Out-of-Sample: 2025-01~2026-12）\n")

    factor_models = [
        ra.LedgerConfig("0050_BuyHold", "0050 買進持有基準", buy_and_hold_0050=True),
        ra.LedgerConfig("M1_PureMomR2_RB8", "純價量 v4.3（100% 動能R²，無營收/投信）", top_n=4, rank_buffer_n=8, r2_weight=0.25, w_mom=1.0, w_rev=0.0, w_trust=0.0),
        ra.LedgerConfig("M2_Live_v43_Exact", "現行實盤公式（45%動能+35%營收+20%投信+融資濾網, RB8）", top_n=4, rank_buffer_n=8, r2_weight=0.25, w_mom=0.45, w_rev=0.35, w_trust=0.20, use_margin_filter=True),
        ra.LedgerConfig("M3_Live_NoMargin", "現行三因子（45/35/20，關閉融資過熱濾網, RB8）", top_n=4, rank_buffer_n=8, r2_weight=0.25, w_mom=0.45, w_rev=0.35, w_trust=0.20, use_margin_filter=False),
        ra.LedgerConfig("M4_Mom60_Rev40_RB10", "去投信追高版（60%動能+40%營收+0%投信, RB10）", top_n=4, rank_buffer_n=10, r2_weight=0.25, w_mom=0.60, w_rev=0.40, w_trust=0.0, use_margin_filter=False),
        ra.LedgerConfig("M5_Mom55_Rev35_Tr10_RB10", "降投信溫和版（55%動能+35%營收+10%投信, RB10）", top_n=4, rank_buffer_n=10, r2_weight=0.25, w_mom=0.55, w_rev=0.35, w_trust=0.10, use_margin_filter=False),
    ]

    step3_rows = []
    for cfg in factor_models:
        tr_full = ra.evaluate_tranched_variant(cfg, panels_5y, ind_5y, start_idx=start_3f_idx)
        eq = tr_full["equity_series"]
        is_stat = calc_subperiod_stats(eq, bt3_start, "2024-12-31")
        oos_stat = calc_subperiod_stats(eq, "2025-01-01", bt3_end)
        row = {
            "name": cfg.name,
            "label_zh": cfg.label_zh,
            "full_cagr_mean": tr_full["cagr_mean"],
            "full_cagr_std": tr_full["cagr_std"],
            "full_sharpe_mean": tr_full["sharpe_mean"],
            "full_mdd_mean": tr_full["mdd_mean"],
            "full_mdd_worst": tr_full["mdd_worst"],
            "fee_drag_pct": tr_full["fee_drag_mean_pct"],
            "in_sample_2022_2024": is_stat,
            "out_of_sample_2025_2026": oos_stat,
        }
        step3_rows.append(row)
        print(
            f"  {cfg.name:<24} | 全期均CAGR {tr_full['cagr_mean']:5.2f}% (Sh {tr_full['sharpe_mean']:.2f}, MDD {tr_full['mdd_mean']:6.2f}%) "
            f"|| IS(~24): CAGR {is_stat['cagr_pct']:5.1f}%, Sh {is_stat['sharpe']:.2f}, MDD {is_stat['mdd_pct']:5.1f}% "
            f"|| OOS(25-26): CAGR {oos_stat['cagr_pct']:5.1f}%, Sh {oos_stat['sharpe']:.2f}, MDD {oos_stat['mdd_pct']:5.1f}%"
        )
    report["step3_three_factor_walkforward"] = step3_rows

    # =========================================================================
    # STEP 2：10 年期（2016-12 ～ 2026-12）× 320 檔擴展母體 ＋ 動態時點 Top 120 流動性入池壓力測試
    # =========================================================================
    panels_10y, meta_10y = ra.load_or_build_clean_panels(universe_size=320, period="10y", refresh=False)
    cal_10y = panels_10y["Close"].index
    tks_10y = list(panels_10y["Close"].columns)
    rev_10y = fetch_or_load_monthly_revenue(tks_10y, cal_10y, refresh=False)

    ind_10y = ra.precompute_ledger_indicators(
        panels_10y,
        extra_factors={"rev_sustained": rev_10y},
    )
    start_10y = 130
    bt10_start = cal_10y[start_10y].strftime("%Y-%m-%d")
    bt10_end = cal_10y[-1].strftime("%Y-%m-%d")

    print(f"\n================ Step 2：10 年期空頭洗禮 ＋ 動態時點入池去存活者偏差實測（{bt10_start} ～ {bt10_end}｜母體 {meta_10y['universe_loaded']} 檔）================")

    models_10y = [
        ra.LedgerConfig("0050_BuyHold_10Y", "0050 買進持有（10 年基準）", buy_and_hold_0050=True),
        ra.LedgerConfig("StaticPool320_MomR2", "靜態全母體（無動態門檻，純動能R², RB8）", top_n=4, rank_buffer_n=8, r2_weight=0.25, dynamic_top_k=0),
        ra.LedgerConfig("PIT120_v40_Base", "動態時點 Top120｜v4.0 無緩衝無R²", top_n=4, rank_buffer_n=4, r2_weight=0.0, dynamic_top_k=120),
        ra.LedgerConfig("PIT120_v43_MomR2_RB8", "動態時點 Top120｜v4.3 動能R² (RB8)", top_n=4, rank_buffer_n=8, r2_weight=0.25, dynamic_top_k=120),
        ra.LedgerConfig("PIT120_Mom60_Rev40_RB10", "動態時點 Top120｜60%動能R² + 40%月營收 (RB10)", top_n=4, rank_buffer_n=10, r2_weight=0.25, w_mom=0.60, w_rev=0.40, dynamic_top_k=120),
    ]

    bear_regimes = [
        ("2018_貿易戰震盪空頭", "2018-01-23", "2019-01-04"),
        ("2020_Q1疫情熔斷崩盤", "2020-01-20", "2020-03-31"),
        ("2022_升息熊市全週期", "2022-01-03", "2022-10-25"),
    ]

    step2_rows = []
    eq_10y_map: dict[str, pd.Series] = {}
    for cfg in models_10y:
        tr = ra.evaluate_tranched_variant(cfg, panels_10y, ind_10y, start_idx=start_10y)
        eq = tr["equity_series"]
        eq_10y_map[cfg.name] = eq
        bears = {bname: calc_subperiod_stats(eq, b0, b1) for bname, b0, b1 in bear_regimes}
        row = {
            "name": cfg.name,
            "label_zh": cfg.label_zh,
            "years": tr["years"],
            "cagr_mean": tr["cagr_mean"],
            "cagr_std": tr["cagr_std"],
            "cagr_min": tr["cagr_min"],
            "sharpe_mean": tr["sharpe_mean"],
            "sharpe_min": tr["sharpe_min"],
            "mdd_mean": tr["mdd_mean"],
            "mdd_worst": tr["mdd_worst"],
            "calmar_mean": tr["calmar_mean"],
            "avg_exposure_pct": tr["avg_exposure_pct"],
            "fee_drag_mean_pct": tr["fee_drag_mean_pct"],
            "bear_regimes": bears,
        }
        step2_rows.append(row)
        print(
            f"  {cfg.name:<24} | 10Y均CAGR {tr['cagr_mean']:5.2f}% ± {tr['cagr_std']:4.2f}% (最差 {tr['cagr_min']:5.2f}%) "
            f"| Sh {tr['sharpe_mean']:.2f} | 均MDD {tr['mdd_mean']:6.2f}% (最差 {tr['mdd_worst']:6.2f}%) | 曝險 {tr['avg_exposure_pct']:4.1f}%"
        )
        b_str = "    ↳ 三大空頭表現: " + " | ".join(
            f"{bn}: 報酬 {bs.get('ret_pct', 0):+5.1f}% (MDD {bs.get('mdd_pct', 0):5.1f}%)"
            for bn, bs in bears.items() if bs
        )
        print(b_str)

    # 逐年報酬表（2017~2026）
    eq_df = pd.DataFrame(eq_10y_map)
    yearly_table: dict[str, dict[str, float]] = {}
    print("\n  [10 年逐年報酬對照 (%)]")
    for yr, g in eq_df.groupby(eq_df.index.year):
        yearly_table[str(yr)] = {}
        line = f"    {yr}: "
        first_pos = eq_df.index.get_loc(g.index[0])
        for col in eq_df.columns:
            base_v = float(eq_df[col].iloc[first_pos - 1]) if first_pos > 0 else float(g[col].iloc[0])
            r_yr = round((float(g[col].iloc[-1]) / base_v - 1.0) * 100.0, 2)
            yearly_table[str(yr)][col] = r_yr
            line += f"{col}={r_yr:+6.1f}%  "
        print(line)

    report["step2_10y_pit_meta"] = meta_10y
    report["step2_10y_pit_results"] = step2_rows
    report["step2_10y_yearly_returns"] = yearly_table

    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nStep 2 & Step 3 完整實證報告已寫入：{OUT_JSON}")


if __name__ == "__main__":
    main()
