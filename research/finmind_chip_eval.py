r"""FinMind 台股深度籌碼因子 — 4 年嚴格無前視偏誤實證回測（finmind_chip_eval.py）。

驗證目標：
  使用 FinMind 免費額度可取得的 4 大台股獨有籌碼資料集（永久快取於 backtest_cache/）：
    1. TaiwanStockInstitutionalInvestorsBuySell（投信／外資 5 日與 20 日買賣超、土洋同買）
    2. TaiwanStockDayTrading（每日與 5 日均當沖比，驗證當沖過熱／隔日沖陷阱）
    3. TaiwanStockMarginPurchaseShortSale（10 日融資增幅、券資比軋空）
    4. TaiwanStockSecuritiesLending（借券異常放量與借券費率預警）

  嚴格零前視偏誤（T 日收盤籌碼僅能用於 T+1 開盤進場與 T+1 起算報酬），同時檢驗：
    A. 1～7 天零股短線（含現行 0050 Vol10 < 25% 高波防雷閘門，並檢驗與 Kronos-mini 是否可疊加）
    B. 長線月頻雙引擎 v4.3（TrendR2 25% + Rank Buffer Top 8）

使用方式：
  .\.venv\Scripts\python.exe -u finmind_chip_eval.py
"""

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import json
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import backtest_lab as blab
import free_tw_all_picker as picker
import kronos_monthly_eval as kme
import short_term_backtest as stb

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "backtest_cache"
CHIP_CACHE_FILE = CACHE_DIR / "finmind_chips_4y_n120.pkl"
REPORT_FILE = CACHE_DIR / "finmind_chip_eval_report.json"

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
START_DATE = "2022-10-01"
END_DATE = "2026-12-26"


def get_finmind_token() -> str:
    """讀取 .env 內的 FINMIND_TOKEN"""
    picker.load_dotenv_file()
    return os.environ.get("FINMIND_TOKEN", "").strip()


def fetch_fm_single(session: requests.Session, token: str, dataset: str, stock_id: str) -> list[dict]:
    """抓取單一股票單一資料集（含重試與 402 額度保護）"""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    params = {
        "dataset": dataset,
        "data_id": stock_id,
        "start_date": START_DATE,
        "end_date": END_DATE,
    }
    for attempt in range(3):
        try:
            r = session.get(FINMIND_URL, params=params, headers=headers, timeout=25)
            if r.status_code == 200:
                j = r.json()
                return j.get("data", []) or []
            if r.status_code == 402:
                raise RuntimeError("FINMIND_QUOTA_EXCEEDED")
            time.sleep(0.8 * (attempt + 1))
        except RuntimeError:
            raise
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return []


def build_or_load_chip_panels(panels: dict[str, pd.DataFrame], refresh: bool = False) -> dict[str, pd.DataFrame]:
    """下載並整理近 4 年籌碼因子矩陣（與 panels['Close'] 日期／欄位精準對齊）"""
    if not refresh and CHIP_CACHE_FILE.exists():
        print(f"使用本地 FinMind 籌碼快取（{CHIP_CACHE_FILE.name}）...")
        with open(CHIP_CACHE_FILE, "rb") as f:
            return pickle.load(f)

    token = get_finmind_token()
    if not token:
        raise RuntimeError("找不到 FINMIND_TOKEN，請確認 .env 設定。")

    close_df = panels["Close"]
    vol_df = panels["Volume"]
    dates = close_df.index
    tickers = [c for c in close_df.columns if c != "0050.TW"]
    code_to_tk = {tk.split(".")[0]: tk for tk in tickers}
    codes = sorted(code_to_tk.keys())

    # 預先配置各項原始日頻矩陣
    raw_names = [
        "it_net",          # 投信單日淨買超（股）
        "fi_net",          # 外資單日淨買超（股）
        "dl_net",          # 自營商單日淨買超（股）
        "dt_vol",          # 當沖成交股數
        "margin_bal",      # 融資餘額（張）
        "short_bal",       # 融券餘額（張）
        "lend_vol",        # 借券單日成交量（張）
        "lend_fee_wavg",   # 借券加權平均費率（%）
    ]
    mats = {k: pd.DataFrame(np.nan, index=dates, columns=tickers, dtype=np.float64) for k in raw_names}

    datasets = [
        "TaiwanStockInstitutionalInvestorsBuySell",
        "TaiwanStockDayTrading",
        "TaiwanStockMarginPurchaseShortSale",
        "TaiwanStockSecuritiesLending",
    ]
    total_jobs = len(codes) * len(datasets)
    print(f"準備從 FinMind 下載 {len(codes)} 檔 × {len(datasets)} 組籌碼（共 {total_jobs} 次請求，2022-10 ～ 2026-12）...")

    session = requests.Session()
    t0 = time.time()
    done_cnt = 0
    quota_hit = False

    def worker(ds: str, code: str):
        rows = fetch_fm_single(session, token, ds, code)
        return ds, code, rows

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(worker, ds, code) for ds in datasets for code in codes]
        for fut in as_completed(futs):
            try:
                ds, code, rows = fut.result()
            except RuntimeError as e:
                if "QUOTA" in str(e):
                    quota_hit = True
                    print("⚠️ 觸及 FinMind 每小時額度上限，已保留目前已下載資料。")
                    break
                continue
            done_cnt += 1
            tk = code_to_tk[code]
            if rows:
                df_r = pd.DataFrame(rows)
                df_r["date"] = pd.to_datetime(df_r["date"])
                if ds == "TaiwanStockInstitutionalInvestorsBuySell":
                    df_r["net"] = pd.to_numeric(df_r["buy"], errors="coerce").fillna(0.0) - pd.to_numeric(df_r["sell"], errors="coerce").fillna(0.0)
                    piv = df_r.pivot_table(index="date", columns="name", values="net", aggfunc="sum")
                    if "Investment_Trust" in piv.columns:
                        mats["it_net"][tk] = piv["Investment_Trust"].reindex(dates)
                    fi_cols = [c for c in ["Foreign_Investor", "Foreign_Dealer_Self"] if c in piv.columns]
                    if fi_cols:
                        mats["fi_net"][tk] = piv[fi_cols].sum(axis=1).reindex(dates)
                    dl_cols = [c for c in ["Dealer_self", "Dealer_Hedging"] if c in piv.columns]
                    if dl_cols:
                        mats["dl_net"][tk] = piv[dl_cols].sum(axis=1).reindex(dates)
                elif ds == "TaiwanStockDayTrading":
                    df_r["Volume"] = pd.to_numeric(df_r["Volume"], errors="coerce")
                    s = df_r.groupby("date")["Volume"].sum()
                    mats["dt_vol"][tk] = s.reindex(dates)
                elif ds == "TaiwanStockMarginPurchaseShortSale":
                    df_r["mb"] = pd.to_numeric(df_r["MarginPurchaseTodayBalance"], errors="coerce")
                    df_r["sb"] = pd.to_numeric(df_r["ShortSaleTodayBalance"], errors="coerce")
                    g = df_r.groupby("date")[["mb", "sb"]].last()
                    mats["margin_bal"][tk] = g["mb"].reindex(dates)
                    mats["short_bal"][tk] = g["sb"].reindex(dates)
                elif ds == "TaiwanStockSecuritiesLending":
                    df_r["vol"] = pd.to_numeric(df_r["volume"], errors="coerce").fillna(0.0)
                    df_r["fee"] = pd.to_numeric(df_r["fee_rate"], errors="coerce").fillna(0.0)
                    df_r["vf"] = df_r["vol"] * df_r["fee"]
                    g = df_r.groupby("date")[["vol", "vf"]].sum()
                    mats["lend_vol"][tk] = g["vol"].reindex(dates)
                    wavg = np.where(g["vol"] > 0, g["vf"] / g["vol"], np.nan)
                    mats["lend_fee_wavg"][tk] = pd.Series(wavg, index=g.index).reindex(dates)

            if done_cnt % 60 == 0 or done_cnt == total_jobs:
                elapsed = time.time() - t0
                print(f"  下載進度：{done_cnt}/{total_jobs} ({done_cnt/total_jobs*100:.1f}%)｜耗時 {elapsed:.1f}s")

    # 計算衍生無前視因子矩陣（全數僅使用 <= T 日資訊）
    vol_sat = vol_df[tickers].replace(0, np.nan)
    close_sat = close_df[tickers]
    val_sat = (close_sat * vol_sat).replace(0, np.nan)

    it_net = mats["it_net"].fillna(0.0)
    fi_net = mats["fi_net"].fillna(0.0)
    inst_net = it_net + fi_net

    # 1) 投信／外資買超佔成交量比（消除股本大小偏差）與連買天數
    it_5d_sum = it_net.rolling(5, min_periods=3).sum()
    fi_5d_sum = fi_net.rolling(5, min_periods=3).sum()
    it_20d_sum = it_net.rolling(20, min_periods=10).sum()
    fi_20d_sum = fi_net.rolling(20, min_periods=10).sum()
    vol_5d_sum = vol_sat.rolling(5, min_periods=3).sum().replace(0, np.nan)
    vol_20d_sum = vol_sat.rolling(20, min_periods=10).sum().replace(0, np.nan)

    factors = {
        "it_ratio_5d": (it_5d_sum / vol_5d_sum) * 100.0,
        "fi_ratio_5d": (fi_5d_sum / vol_5d_sum) * 100.0,
        "inst_ratio_5d": ((it_5d_sum + fi_5d_sum) / vol_5d_sum) * 100.0,
        "it_buy_days_5d": (it_net > 0).astype(float).rolling(5, min_periods=3).sum(),
        "fi_buy_days_5d": (fi_net > 0).astype(float).rolling(5, min_periods=3).sum(),
        "both_buy_5d": ((it_5d_sum > 0) & (fi_5d_sum > 0)).astype(float),
        "it_ratio_20d": (it_20d_sum / vol_20d_sum) * 100.0,
        "fi_ratio_20d": (fi_20d_sum / vol_20d_sum) * 100.0,
        # 2) 當沖比（注意 FinMind 當沖 Volume 單位為股，對應 Yahoo Volume 單位為股）
        "dt_ratio_1d": (mats["dt_vol"] / vol_sat).clip(0, 1.0) * 100.0,
        "dt_ratio_5d": (mats["dt_vol"].rolling(5, min_periods=3).sum() / vol_5d_sum).clip(0, 1.0) * 100.0,
        # 3) 融資 10 日增幅（%）與券資比（%）
        "margin_10d_pct": ((mats["margin_bal"] / mats["margin_bal"].shift(10).replace(0, np.nan)) - 1.0) * 100.0,
        "short_margin_ratio": (mats["short_bal"] / mats["margin_bal"].replace(0, np.nan)) * 100.0,
        "short_5d_chg": mats["short_bal"] - mats["short_bal"].shift(5),
        # 4) 借券量比（5日均借券 / 60日均借券）與 5日平均借券費率
        "lend_5d_vs_60d": (
            mats["lend_vol"].fillna(0.0).rolling(5, min_periods=3).mean()
            / mats["lend_vol"].fillna(0.0).rolling(60, min_periods=20).mean().replace(0, np.nan)
        ),
        "lend_fee_5d": mats["lend_fee_wavg"].rolling(5, min_periods=1).mean(),
        "lend_vol_5d_ratio": (
            (mats["lend_vol"].fillna(0.0) * 1000.0).rolling(5, min_periods=3).sum() / vol_5d_sum
        ) * 100.0,
    }

    if not quota_hit:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(CHIP_CACHE_FILE, "wb") as f:
            pickle.dump(factors, f)
        print(f"已永久快取籌碼因子矩陣至 {CHIP_CACHE_FILE}")
    return factors


def simulate_single_trade(tk: str, sig_idx: int, stag: str, panels: dict[str, pd.DataFrame]):
    """嚴格沿用 short_term_backtest.py 的 T+1 開盤進場、+4.5% 跳空放棄、-7% 收盤硬停損與滿 7 日結算"""
    dates = panels["Close"].index
    n_days = len(dates)
    entry_idx = sig_idx + 1
    if entry_idx >= n_days:
        return None
    open_px = panels["Open"].iloc[entry_idx][tk]
    prev_close = panels["Close"].iloc[sig_idx][tk]
    if not (np.isfinite(open_px) and open_px > 0 and np.isfinite(prev_close) and prev_close > 0):
        return None
    if (open_px / prev_close - 1.0) > 0.045:
        return None

    buy_px = float(open_px) * (1.0 + stb.SLIPPAGE_ONE_WAY)
    alloc = stb.POSITION_BUDGET
    fee = max(1.0, alloc * stb.BUY_FEE)
    shares = (alloc - fee) / buy_px

    exit_idx = min(entry_idx + stb.HOLD_DAYS - 1, n_days - 1)
    raw_exit_px = float(panels["Close"].iloc[exit_idx][tk])
    reason = f"滿{stb.HOLD_DAYS}日結算"
    for d in range(entry_idx, exit_idx + 1):
        cl = float(panels["Close"].iloc[d][tk])
        if not (np.isfinite(cl) and cl > 0):
            continue
        if (cl / buy_px - 1.0) <= stb.CLOSE_STOP_LOSS:
            exit_idx = d
            raw_exit_px = cl
            reason = "收盤-7%硬停損"
            break
    if not (np.isfinite(raw_exit_px) and raw_exit_px > 0):
        return None

    sell_px = raw_exit_px * (1.0 - stb.SLIPPAGE_ONE_WAY)
    gross_val = shares * sell_px
    sell_fee = max(1.0, gross_val * stb.SELL_FEE)
    tax = gross_val * stb.STOCK_TAX
    net_proceeds = gross_val - sell_fee - tax
    gross_ret = (raw_exit_px / buy_px) - 1.0
    net_ret = (net_proceeds / alloc) - 1.0
    return stb.TradeRecord(
        strategy=stag,
        ticker=tk,
        entry_date=dates[entry_idx],
        exit_date=dates[exit_idx],
        entry_px=buy_px,
        exit_px=sell_px,
        hold_days=exit_idx - entry_idx + 1,
        gross_ret=gross_ret,
        net_ret=net_ret,
        exit_reason=reason,
    )


def spearman_ic(a: pd.Series, b: pd.Series) -> float:
    """無 scipy 依賴之 Spearman 等級相關係數"""
    return float(a.rank().corr(b.rank()))


def eval_short_term_factors(panels: dict[str, pd.DataFrame], factors: dict[str, pd.DataFrame]) -> dict:
    """全面檢驗各籌碼因子對 1～7 天短線（BC_Proven_Combined）的訊號層級與實戰組合效果"""
    ind = stb.precompute_short_indicators(panels)
    close_df = panels["Close"]
    dates = close_df.index
    start_idx = 250

    # 計算現行線上版 0050 Vol10 高波防雷閘門（Vol10 < 25%）
    ret0 = close_df["0050.TW"].pct_change()
    vol10_0 = ret0.rolling(10).std() * np.sqrt(252.0) * 100.0

    # 讀取既有 Kronos-mini 4年快取分數（檢驗疊加效應）
    kronos_cache_path = CACHE_DIR / "kronos_mini_lb120_s5_scores.json"
    kronos_scores = json.loads(kronos_cache_path.read_text(encoding="utf-8")) if kronos_cache_path.exists() else {}

    # 蒐集所有 BC 短線訊號事件並預先計算該訊號若進場的真實含稅費淨報酬
    records = []
    daily_sigs: dict[int, list[dict]] = {}
    for idx in range(start_idx, len(dates) - 1):
        sigs = stb.generate_daily_signals(idx, "BC_Proven_Combined", panels, ind)
        if not sigs:
            continue
        dt_str = dates[idx].strftime("%Y-%m-%d")
        v10 = float(vol10_0.iloc[idx]) if np.isfinite(vol10_0.iloc[idx]) else 99.0
        high_vol_ok = v10 < 25.0

        day_list = []
        for tk, stag, m60 in sigs:
            tr = simulate_single_trade(tk, idx, stag, panels)
            if tr is None:
                continue
            k_key = f"{dt_str}|{tk}"
            k_obj = kronos_scores.get(k_key, {})
            k_pred = float(k_obj["pred_ret_pct"]) if isinstance(k_obj, dict) and "pred_ret_pct" in k_obj else np.nan
            rec = {
                "idx": idx,
                "date": dt_str,
                "year": dates[idx].year,
                "tk": tk,
                "stag": stag,
                "m60": m60,
                "net_ret": tr.net_ret * 100.0,
                "high_vol_ok": high_vol_ok,
                "kronos_pred": k_pred,
                "trade": tr,
            }
            for fname, fdf in factors.items():
                val = fdf.iloc[idx][tk] if tk in fdf.columns else np.nan
                rec[fname] = float(val) if np.isfinite(val) else np.nan
            records.append(rec)
            day_list.append(rec)
        if day_list:
            daily_sigs[idx] = day_list

    df_sig = pd.DataFrame(records)
    print(f"\n================ 一、短線 1～7 天（BC 聯軍）籌碼單因子訊號檢定（n={len(df_sig)}） ================")

    def stats_of(sub: pd.DataFrame) -> dict:
        if len(sub) == 0:
            return {"n": 0, "win": 0.0, "avg": 0.0, "med": 0.0, "pf": 0.0}
        r = sub["net_ret"].values
        gp = r[r > 0].sum()
        gl = -r[r < 0].sum()
        pf = float(gp / gl) if gl > 0 else 9.99
        return {
            "n": int(len(sub)),
            "win": round(float((r > 0).mean() * 100.0), 1),
            "avg": round(float(r.mean()), 2),
            "med": round(float(np.median(r)), 2),
            "pf": round(pf, 2),
        }

    # 1.1 各因子 Spearman IC 與 Top/Bottom 分組比較（全部訊號 & 現行 Vol10<25% 過濾後）
    factor_summary = {}
    print(f"{'因子名稱':20s} | {'有效筆':>5s} | {'IC(全)':>7s} | {'IC(低波)':>8s} | {'高分半PF':>8s} | {'低分半PF':>8s} | {'高分均報':>8s} | {'低分均報':>8s}")
    print("-" * 92)
    for fname in factors.keys():
        sub_all = df_sig.dropna(subset=[fname])
        sub_lv = sub_all[sub_all["high_vol_ok"]]
        if len(sub_all) < 50:
            continue
        ic_all = spearman_ic(sub_all[fname], sub_all["net_ret"])
        ic_lv = spearman_ic(sub_lv[fname], sub_lv["net_ret"]) if len(sub_lv) >= 30 else np.nan
        med = sub_all[fname].median()
        hi = stats_of(sub_all[sub_all[fname] > med])
        lo = stats_of(sub_all[sub_all[fname] <= med])
        factor_summary[fname] = {
            "n": len(sub_all),
            "ic_all": round(ic_all, 4),
            "ic_low_vol": round(ic_lv, 4) if np.isfinite(ic_lv) else None,
            "hi_pf": hi["pf"],
            "lo_pf": lo["pf"],
            "hi_avg": hi["avg"],
            "lo_avg": lo["avg"],
        }
        print(
            f"{fname:20s} | {len(sub_all):5d} | {ic_all:+7.4f} | {ic_lv:+8.4f} | "
            f"{hi['pf']:8.2f} | {lo['pf']:8.2f} | {hi['avg']:+7.2f}% | {lo['avg']:+7.2f}%"
        )

    # 1.2 實務明確規則分組檢定（對現行 Vol10<25% 過濾後的訊號）
    df_lv = df_sig[df_sig["high_vol_ok"]].copy()
    print(f"\n--- 短線實務規則檢定（於現行 0050 Vol10 < 25% 閘門內，基準 n={len(df_lv)}） ---")
    rule_defs = [
        ("現行基準 (Vol10<25%)", pd.Series(True, index=df_lv.index)),
        ("當沖比濾網: 1日當沖 < 50%", df_lv["dt_ratio_1d"].isna() | (df_lv["dt_ratio_1d"] < 50.0)),
        ("當沖比濾網: 1日當沖 < 40%", df_lv["dt_ratio_1d"].isna() | (df_lv["dt_ratio_1d"] < 40.0)),
        ("當沖比濾網: 5日當沖 < 45%", df_lv["dt_ratio_5d"].isna() | (df_lv["dt_ratio_5d"] < 45.0)),
        ("融資濾網: 10日融資 < +30%（現行）", df_lv["margin_10d_pct"].isna() | (df_lv["margin_10d_pct"] < 30.0)),
        ("融資濾網: 10日融資 < +15%", df_lv["margin_10d_pct"].isna() | (df_lv["margin_10d_pct"] < 15.0)),
        ("融資過熱對照: 10日融資 >= +30%", df_lv["margin_10d_pct"] >= 30.0),
        ("投信加持: 5日投信買超 > 0", df_lv["it_ratio_5d"] > 0.0),
        ("投信連買: 5日投信買 >= 3天", df_lv["it_buy_days_5d"] >= 3.0),
        ("外資加持: 5日外資買超 > 0", df_lv["fi_ratio_5d"] > 0.0),
        ("土洋同買: 5日投信&外資皆買超", df_lv["both_buy_5d"] > 0.5),
        ("法人賣超對照: 5日投信+外資 < 0", df_lv["inst_ratio_5d"] < 0.0),
        ("高券資比(軋空): 券資比 >= 10%", df_lv["short_margin_ratio"] >= 10.0),
        ("借券防雷: 5日借券 < 60日均量2倍", df_lv["lend_5d_vs_60d"].isna() | (df_lv["lend_5d_vs_60d"] < 2.0)),
        ("借券爆量對照: 5日借券 >= 60日2倍", df_lv["lend_5d_vs_60d"] >= 2.0),
        ("借券高費率對照: 5日費率 >= 3%", df_lv["lend_fee_5d"] >= 3.0),
        ("Kronos>0% (現行AI共識)", df_lv["kronos_pred"] > 0.0),
        ("Kronos>0% + 5日當沖<45%", (df_lv["kronos_pred"] > 0.0) & (df_lv["dt_ratio_5d"].isna() | (df_lv["dt_ratio_5d"] < 45.0))),
        ("Kronos>0% + 投信5日買>0", (df_lv["kronos_pred"] > 0.0) & (df_lv["it_ratio_5d"] > 0.0)),
        ("Kronos>0% + 法人5日買>0", (df_lv["kronos_pred"] > 0.0) & (df_lv["inst_ratio_5d"] > 0.0)),
    ]
    rule_results = []
    for label, mask in rule_defs:
        st = stats_of(df_lv[mask])
        # 逐年勝率與平均報酬
        yr_pos = 0
        yr_tot = 0
        for yr in [2023, 2024, 2025, 2026]:
            ys = df_lv[mask & (df_lv["year"] == yr)]
            if len(ys) >= 5:
                yr_tot += 1
                if ys["net_ret"].mean() > 0:
                    yr_pos += 1
        rule_results.append({"rule": label, **st, "pos_years": f"{yr_pos}/{yr_tot}"})
        print(
            f"  {label:32s} | n={st['n']:4d} | 勝率 {st['win']:5.1f}% | 均報 {st['avg']:+6.2f}% | "
            f"中位 {st['med']:+6.2f}% | PF {st['pf']:5.2f} | 正報酬年 {yr_pos}/{yr_tot}"
        )

    # 1.3 實戰 3 倉組合層級模擬（2.5萬 × 3 倉，0050 Vol10 < 25% 基準 vs 加入各籌碼規則）
    def sim_3slot(filter_fn, sort_key_fn=None) -> dict:
        cash = stb.INITIAL_CAPITAL
        active: list[dict] = []
        equity_hist = []
        closed = []
        for idx in range(start_idx, len(dates)):
            dt = dates[idx]
            still = []
            for pos in active:
                if idx >= pos["exit_idx"]:
                    cash += pos["alloc"] * (1.0 + pos["trade"].net_ret)
                    closed.append(pos["trade"])
                else:
                    still.append(pos)
            active = still

            if idx in daily_sigs and len(active) < stb.MAX_CONCURRENT_POS:
                cands = [r for r in daily_sigs[idx] if r["high_vol_ok"] and filter_fn(r)]
                if sort_key_fn is not None:
                    cands.sort(key=sort_key_fn, reverse=True)
                held_tks = {p["tk"] for p in active}
                for rec in cands:
                    if len(active) >= stb.MAX_CONCURRENT_POS or cash < 10000:
                        break
                    if rec["tk"] in held_tks:
                        continue
                    alloc = min(stb.POSITION_BUDGET, cash)
                    cash -= alloc
                    exit_idx = dates.get_loc(rec["trade"].exit_date)
                    active.append({"tk": rec["tk"], "alloc": alloc, "exit_idx": exit_idx, "trade": rec["trade"]})
                    held_tks.add(rec["tk"])

            # 每日收盤估算淨值
            mv = 0.0
            for pos in active:
                px = float(close_df.iloc[idx][pos["tk"]])
                epx = pos["trade"].entry_px
                mv += pos["alloc"] * (px / epx) if (np.isfinite(px) and epx > 0) else pos["alloc"]
            equity_hist.append((dt, cash + mv))

        # 結算期末未平倉
        eq = pd.Series([v for _, v in equity_hist], index=[d for d, _ in equity_hist])
        tot_ret = (eq.iloc[-1] / stb.INITIAL_CAPITAL - 1.0) * 100.0
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        cagr = ((eq.iloc[-1] / stb.INITIAL_CAPITAL) ** (1.0 / yrs) - 1.0) * 100.0 if yrs > 0 else 0.0
        mdd = ((eq / eq.cummax()) - 1.0).min() * 100.0
        dr = eq.pct_change().dropna()
        sharpe = float((dr.mean() / dr.std()) * np.sqrt(252.0)) if dr.std() > 0 else 0.0
        rets = np.array([t.net_ret for t in closed])
        win = float((rets > 0).mean() * 100.0) if len(rets) else 0.0
        gp = rets[rets > 0].sum() if len(rets) else 0.0
        gl = -rets[rets < 0].sum() if len(rets) else 0.0
        pf = float(gp / gl) if gl > 0 else 0.0
        return {
            "trades": len(closed),
            "win": round(win, 1),
            "pf": round(pf, 2),
            "tot_ret": round(tot_ret, 2),
            "cagr": round(cagr, 2),
            "mdd": round(mdd, 2),
            "sharpe": round(sharpe, 2),
        }

    port_variants = [
        ("現行基準 (Vol10<25%)", lambda r: True, None),
        ("+ 1日當沖 < 45%", lambda r: (not np.isfinite(r["dt_ratio_1d"])) or r["dt_ratio_1d"] < 45.0, None),
        ("+ 5日當沖 < 45%", lambda r: (not np.isfinite(r["dt_ratio_5d"])) or r["dt_ratio_5d"] < 45.0, None),
        ("+ 10日融資 < 30%", lambda r: (not np.isfinite(r["margin_10d_pct"])) or r["margin_10d_pct"] < 30.0, None),
        ("+ 投信5日買超 > 0", lambda r: np.isfinite(r["it_ratio_5d"]) and r["it_ratio_5d"] > 0.0, None),
        ("+ 法人(投+外)5日買超 > 0", lambda r: np.isfinite(r["inst_ratio_5d"]) and r["inst_ratio_5d"] > 0.0, None),
        ("+ 優先排法人買超強度", lambda r: True, lambda r: r["inst_ratio_5d"] if np.isfinite(r["inst_ratio_5d"]) else -999.0),
        ("+ 借券5日 < 60日均量2倍", lambda r: (not np.isfinite(r["lend_5d_vs_60d"])) or r["lend_5d_vs_60d"] < 2.0, None),
        ("+ 借券費率 < 3%", lambda r: (not np.isfinite(r["lend_fee_5d"])) or r["lend_fee_5d"] < 3.0, None),
        ("+ 低當沖(<45%) + 法人買>0", lambda r: ((not np.isfinite(r["dt_ratio_5d"])) or r["dt_ratio_5d"] < 45.0) and (np.isfinite(r["inst_ratio_5d"]) and r["inst_ratio_5d"] > 0.0), None),
        ("+ 現行 Kronos>0%", lambda r: np.isfinite(r["kronos_pred"]) and r["kronos_pred"] > 0.0, None),
        ("+ Kronos>0% + 5日當沖<45%", lambda r: np.isfinite(r["kronos_pred"]) and r["kronos_pred"] > 0.0 and ((not np.isfinite(r["dt_ratio_5d"])) or r["dt_ratio_5d"] < 45.0), None),
        ("+ Kronos>0% + 法人5日買>0", lambda r: np.isfinite(r["kronos_pred"]) and r["kronos_pred"] > 0.0 and (np.isfinite(r["inst_ratio_5d"]) and r["inst_ratio_5d"] > 0.0), None),
    ]
    print("\n--- 短線實戰 3 倉組合對照（4 年含 0.76%/筆真實零股摩擦） ---")
    print(f"{'組合名稱':28s} | {'筆數':>4s} | {'勝率':>6s} | {'PF':>5s} | {'4年報酬':>8s} | {'CAGR':>7s} | {'MDD':>7s} | {'Sharpe':>6s}")
    print("-" * 88)
    port_results = []
    for name, fn, sk in port_variants:
        res = sim_3slot(fn, sk)
        port_results.append({"name": name, **res})
        print(
            f"{name:28s} | {res['trades']:4d} | {res['win']:5.1f}% | {res['pf']:5.2f} | "
            f"{res['tot_ret']:+7.2f}% | {res['cagr']:+6.2f}% | {res['mdd']:+6.2f}% | {res['sharpe']:6.2f}"
        )

    return {"factor_ic": factor_summary, "rules": rule_results, "portfolio": port_results}


def eval_monthly_factors(panels: dict[str, pd.DataFrame], factors: dict[str, pd.DataFrame]) -> dict:
    """檢驗 FinMind 籌碼因子對長線月頻雙引擎 v4.3 的 20 日前瞻 IC 與組合績效影響"""
    close_df = panels["Close"]
    val_df = close_df * panels["Volume"]
    dates = close_df.index
    sat_cols = [c for c in close_df.columns if c != "0050.TW"]
    start_idx = 250

    ind = blab.precompute_indicators(close_df, val_df)
    decision_days, elig_cache, _ = kme.collect_monthly_decision_events(panels, ind, start_idx, top_k_cands=20)

    # 計算月頻候選股未來 20 個交易日（T+1 收盤到 T+21 收盤）報酬率之 IC
    rows = []
    for idx in decision_days:
        if idx + 21 >= len(dates):
            continue
        df_e = elig_cache[idx].head(20)
        for _, r in df_e.iterrows():
            tk = r["tk"]
            p_start = float(close_df.iloc[idx + 1][tk])
            p_end = float(close_df.iloc[idx + 21][tk])
            if not (np.isfinite(p_start) and np.isfinite(p_end) and p_start > 0):
                continue
            fwd20 = (p_end / p_start - 1.0) * 100.0
            rec = {"idx": idx, "date": dates[idx].strftime("%Y-%m-%d"), "tk": tk, "fwd20": fwd20}
            for fname, fdf in factors.items():
                v = fdf.iloc[idx][tk] if tk in fdf.columns else np.nan
                rec[fname] = float(v) if np.isfinite(v) else np.nan
            rows.append(rec)

    df_m = pd.DataFrame(rows)
    print(f"\n================ 二、長線月頻 v4.3 候選股籌碼單因子 20 日前瞻檢定（n={len(df_m)}） ================")
    print(f"{'因子名稱':20s} | {'有效筆':>5s} | {'IC(20D)':>8s} | {'高半均報':>8s} | {'低半均報':>8s} | {'高半勝率':>8s} | {'低半勝率':>8s}")
    print("-" * 82)
    m_ic = {}
    for fname in factors.keys():
        sub = df_m.dropna(subset=[fname])
        if len(sub) < 50:
            continue
        ic = spearman_ic(sub[fname], sub["fwd20"])
        med = sub[fname].median()
        hi = sub[sub[fname] > med]["fwd20"]
        lo = sub[sub[fname] <= med]["fwd20"]
        m_ic[fname] = {
            "n": len(sub),
            "ic_20d": round(ic, 4),
            "hi_avg": round(float(hi.mean()), 2),
            "lo_avg": round(float(lo.mean()), 2),
        }
        print(
            f"{fname:20s} | {len(sub):5d} | {ic:+8.4f} | {hi.mean():+7.2f}% | {lo.mean():+7.2f}% | "
            f"{(hi > 0).mean()*100:7.1f}% | {(lo > 0).mean()*100:7.1f}%"
        )

    # 月頻 v4.3 實戰組合對照（沿用 kme.run_monthly_variant 邏輯，但支援任意籌碼濾網／加權）
    monthly_rebal, weekly_check = blab.build_event_dates(dates, start_idx)

    def run_v43_with_chip(name: str, filter_fn=None, bonus_col: str | None = None, bonus_w: float = 0.0, higher_is_better: bool = True) -> dict:
        cash = blab.INITIAL_CAPITAL
        holdings: dict[str, dict] = {}
        prev_scale = None
        trade_count = 0
        equity_vals = []
        exposures = []
        pending_target: dict[str, float] | None = None

        for idx in range(start_idx, len(dates)):
            # 1) T 日開盤/收盤執行前一日排程之目標配置（與 backtest_lab 一致：T 日決策，T+1 日收盤價換股計入 T+1 起報酬）
            if pending_target is not None:
                # 先算當前總權益
                nav = cash
                for tk, h in holdings.items():
                    px = float(close_df.iloc[idx][tk])
                    nav += h["shares"] * px

                # 先賣出需減碼或清空的部位
                for tk in list(holdings.keys()):
                    px = float(close_df.iloc[idx][tk])
                    tw = pending_target.get(tk, 0.0)
                    target_val = nav * tw
                    cur_val = holdings[tk]["shares"] * px
                    if tw == 0.0 or cur_val > target_val * 1.05:
                        sell_shares = holdings[tk]["shares"] if tw == 0.0 else (cur_val - target_val) / px
                        tax = blab.ETF_TAX if tk == "0050.TW" else blab.STOCK_TAX
                        proceeds = sell_shares * px * (1.0 - blab.SELL_FEE - tax)
                        cash += proceeds
                        holdings[tk]["shares"] -= sell_shares
                        if holdings[tk]["shares"] <= 1e-6:
                            del holdings[tk]
                        trade_count += 1

                # 再買入需新增或加碼的部位
                nav_now = cash + sum(h["shares"] * float(close_df.iloc[idx][tk]) for tk, h in holdings.items())
                for tk, tw in pending_target.items():
                    if tw <= 0:
                        continue
                    px = float(close_df.iloc[idx][tk])
                    cur_val = holdings[tk]["shares"] * px if tk in holdings else 0.0
                    target_val = nav_now * tw
                    need = target_val - cur_val
                    if need > max(500.0, target_val * 0.05) and cash > 500.0:
                        spend = min(need, cash)
                        buy_shares = spend / (px * (1.0 + blab.BUY_FEE))
                        cash -= spend
                        if tk in holdings:
                            old_s = holdings[tk]["shares"]
                            holdings[tk]["cost"] = (holdings[tk]["cost"] * old_s + px * buy_shares) / (old_s + buy_shares)
                            holdings[tk]["shares"] = old_s + buy_shares
                        else:
                            holdings[tk] = {"shares": buy_shares, "cost": px}
                        trade_count += 1
                pending_target = None

            # 2) 每日紀錄收盤權益與 20% 災難底線檢查
            mv = 0.0
            disaster_hit = []
            for tk, h in holdings.items():
                px = float(close_df.iloc[idx][tk])
                mv += h["shares"] * px
                if tk != "0050.TW" and px <= h["cost"] * (1.0 - blab.DISASTER_SL_PCT):
                    disaster_hit.append(tk)
            nav = cash + mv
            equity_vals.append(nav)
            exposures.append(mv / nav if nav > 0 else 0.0)

            # 3) T 日收盤決策（排程於 T+1 執行）
            is_m = idx in monthly_rebal
            is_w = idx in weekly_check
            if is_m or is_w or disaster_hit:
                p0 = float(close_df.iloc[idx]["0050.TW"])
                m20_0 = float(ind["ma20"].iloc[idx]["0050.TW"])
                m60_0 = float(ind["ma60"].iloc[idx]["0050.TW"])
                m120_0 = float(ind["ma120"].iloc[idx]["0050.TW"])
                new_scale = blab.determine_regime_scale(p0, m20_0, m60_0, m120_0, prev_scale, 0.0)
                changed = (prev_scale is None) or (new_scale != prev_scale)
                prev_scale = new_scale

                if is_m or changed:
                    if new_scale <= 0.0:
                        pending_target = {}
                    else:
                        target_sat_n = 4 if new_scale >= 1.0 else 2
                        df_e = kme.get_eligible_ranked_df(idx, close_df, ind, sat_cols, r2_weight=0.25)
                        if not df_e.empty:
                            # 套用籌碼濾網或加權
                            if filter_fn is not None:
                                keep = []
                                for _, r in df_e.iterrows():
                                    tk = r["tk"]
                                    fvals = {fn: (float(fdf.iloc[idx][tk]) if tk in fdf.columns and np.isfinite(fdf.iloc[idx][tk]) else np.nan) for fn, fdf in factors.items()}
                                    keep.append(bool(filter_fn(fvals)))
                                df_e = df_e[keep].reset_index(drop=True)
                            if bonus_col is not None and bonus_w > 0 and not df_e.empty:
                                vals = [float(factors[bonus_col].iloc[idx][tk]) if tk in factors[bonus_col].columns else np.nan for tk in df_e["tk"]]
                                s_val = pd.Series(vals, index=df_e.index)
                                r_chip = s_val.rank(pct=True, ascending=higher_is_better).fillna(0.5)
                                df_e["final_score"] = (1.0 - bonus_w) * df_e["base_score"] + bonus_w * r_chip
                                df_e = df_e.sort_values("final_score", ascending=False).reset_index(drop=True)

                            # Rank Buffer Top 8 + 相關係數過濾
                            held_sat = [tk for tk in holdings.keys() if tk != "0050.TW" and tk not in disaster_hit]
                            top8 = set(df_e.head(8)["tk"].tolist())
                            selected = [tk for tk in held_sat if tk in top8][:target_sat_n]
                            for tk in df_e["tk"].tolist():
                                if len(selected) >= target_sat_n:
                                    break
                                if tk in selected:
                                    continue
                                # 相關性檢查
                                corr_ok = True
                                for s_tk in selected:
                                    r1 = close_df[tk].iloc[max(0, idx - 60) : idx + 1].pct_change().dropna()
                                    r2 = close_df[s_tk].iloc[max(0, idx - 60) : idx + 1].pct_change().dropna()
                                    if len(r1) >= 20 and len(r2) >= 20 and r1.corr(r2) > blab.MAX_PAIR_CORR:
                                        corr_ok = False
                                        break
                                if corr_ok:
                                    selected.append(tk)
                        else:
                            selected = []

                        tgt = {"0050.TW": 0.5 * new_scale}
                        for tk in selected:
                            tgt[tk] = 0.125
                        pending_target = tgt
                elif disaster_hit:
                    tgt = {}
                    for tk, h in holdings.items():
                        if tk not in disaster_hit:
                            px = float(close_df.iloc[idx][tk])
                            tgt[tk] = (h["shares"] * px) / nav if nav > 0 else 0.0
                    pending_target = tgt

        eq = pd.Series(equity_vals, index=dates[start_idx:])
        tot_ret = (eq.iloc[-1] / blab.INITIAL_CAPITAL - 1.0) * 100.0
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        cagr = ((eq.iloc[-1] / blab.INITIAL_CAPITAL) ** (1.0 / yrs) - 1.0) * 100.0
        mdd = ((eq / eq.cummax()) - 1.0).min() * 100.0
        dr = eq.pct_change().dropna()
        sharpe = float((dr.mean() / dr.std()) * np.sqrt(252.0)) if dr.std() > 0 else 0.0
        calmar = cagr / abs(mdd) if mdd < 0 else 0.0
        return {
            "name": name,
            "tot_ret": round(tot_ret, 2),
            "cagr": round(cagr, 2),
            "mdd": round(mdd, 2),
            "sharpe": round(sharpe, 2),
            "calmar": round(calmar, 2),
            "exposure": round(float(np.mean(exposures) * 100.0), 1),
            "trades": trade_count,
        }

    m_variants = [
        run_v43_with_chip("現行線上版 v4.3 (基準)"),
        run_v43_with_chip("+ 融資濾網: 10日融資 < 30%（現行）", filter_fn=lambda f: (not np.isfinite(f["margin_10d_pct"])) or f["margin_10d_pct"] < 30.0),
        run_v43_with_chip("+ 當沖濾網: 5日當沖 < 45%", filter_fn=lambda f: (not np.isfinite(f["dt_ratio_5d"])) or f["dt_ratio_5d"] < 45.0),
        run_v43_with_chip("+ 借券濾網: 5日費率 < 3%", filter_fn=lambda f: (not np.isfinite(f["lend_fee_5d"])) or f["lend_fee_5d"] < 3.0),
        run_v43_with_chip("+ 借券濾網: 5日借券 < 60日2倍", filter_fn=lambda f: (not np.isfinite(f["lend_5d_vs_60d"])) or f["lend_5d_vs_60d"] < 2.0),
        run_v43_with_chip("+ 投信20日買超 > 0", filter_fn=lambda f: np.isfinite(f["it_ratio_20d"]) and f["it_ratio_20d"] > 0.0),
        run_v43_with_chip("+ 投信20日買超加權 (15%)", bonus_col="it_ratio_20d", bonus_w=0.15, higher_is_better=True),
        run_v43_with_chip("+ 外資20日買超加權 (15%)", bonus_col="fi_ratio_20d", bonus_w=0.15, higher_is_better=True),
        run_v43_with_chip("+ 低當沖加權 (15%)", bonus_col="dt_ratio_5d", bonus_w=0.15, higher_is_better=False),
        run_v43_with_chip("+ 券資比加權 (15%)", bonus_col="short_margin_ratio", bonus_w=0.15, higher_is_better=True),
    ]

    print("\n--- 長線月頻雙引擎 v4.3 實戰組合對照（4 年含真實稅費） ---")
    print(f"{'策略變體':34s} | {'4年報酬':>8s} | {'CAGR':>7s} | {'MDD':>7s} | {'Sharpe':>6s} | {'Calmar':>6s} | {'倉位':>5s} | {'交易':>4s}")
    print("-" * 96)
    for v in m_variants:
        print(
            f"{v['name']:34s} | {v['tot_ret']:+7.2f}% | {v['cagr']:+6.2f}% | {v['mdd']:+6.2f}% | "
            f"{v['sharpe']:6.2f} | {v['calmar']:6.2f} | {v['exposure']:4.1f}% | {v['trades']:4d}"
        )

    return {"factor_ic_20d": m_ic, "portfolio": m_variants}


def main():
    ohlcv_cache = CACHE_DIR / "ohlcv_5y_n120.pkl"
    if not ohlcv_cache.exists():
        raise RuntimeError(f"找不到本地快取 {ohlcv_cache}")
    print(f"載入本地 5 年 OHLCV 快取（{ohlcv_cache.name}）...")
    with open(ohlcv_cache, "rb") as f:
        panels = pickle.load(f)

    factors = build_or_load_chip_panels(panels, refresh=False)
    st_res = eval_short_term_factors(panels, factors)
    mt_res = eval_monthly_factors(panels, factors)

    report = {"short_term": st_res, "monthly": mt_res}
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已匯出完整實證報告：{REPORT_FILE}")


if __name__ == "__main__":
    main()
