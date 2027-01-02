"""台股 1～7 天短線「穩定補滿 4 檔且嚴格正期望」策略制定與 10 年／4 年雙重實證實驗室（short_term_4slot_research.py｜v3.0 正式版）。

核心研究問題與解決方案：
  1. 矛盾診斷：
     - 舊版 v1（B+C+T+D）雖能湊滿 4～5 檔，但 T（投信連買，PF 0.75）與 D（投信順勢，PF 0.97）在真實 T+1 停損與 0.20% 零股滑價下為負期望雜訊（受高股息被動 ETF 換股與土洋對作拖累）。
     - 前版 v2（僅 B+C）雖單筆期望高（PF 1.71），但在 Top 200 池中每日能湊滿 4 檔的天數僅 8.4%（日均 1.25 檔），無法滿足每日 4 檔配置需求。
  2. 資料衛生修復（Zero-Lookahead Data Hygiene）：
     - 自動偵測並回溯校正 Yahoo Finance 未調整之停牌面額分拆／減資斷層（如 6949 1拆20、5536* 1拆2、6919* 1拆2、2204 減資），不動 RawClose/RawOpen 實盤零股股數計算。
     - 以無前視之過去 20 日單日振幅 <= 11.5% 排除興櫃無漲跌幅期與新股首五日極端失真。
  3. v3.0 四象限互補架構（全數通過 4 年 Top-200 雙防雷 In-Sample 2022–2024 與 Pure OOS 2025–2026 正期望檢定）：
     - Tier 1 [🚀 B｜帶量創20日高]：動能點火突破（Close > MA20 > MA60, Mom60 > 20%, 突破 20 日高且量 >= 1.8x）
     - Tier 2 [🎯 C｜回測10日線轉紅]：強勢股首度淺回測十日線收紅反轉（Mom60 > 20%, 前低 <= 10MA, 今日紅 K +1.5%~+7%）
     - Tier 3 [⚡ K｜強勢超跌RSI反轉]：多頭趨勢內極短線急洗止跌（Close > MA20 > MA60, Mom60 > 18%, Rev > 0, 前日 RSI(2) < 25 今日轉紅）
     - Tier 4 [🔥 M｜品質動能營收領頭羊]：高覆蓋率第 4 倉補滿引擎，直接沿用長線 v4.4 經 10 年驗證之品質動能核心
       QualMom = (0.65*Mom60 + 0.35*Mom120) * (0.75 + 0.25*TrendR2_60) 搭配月營收正成長（Rev > 0）與低當沖／低融資過熱防雷，
       並實證「Top-4 續榜免摩擦展期（Day 7 到期若仍在當日 Top 4 榜單則免賣買雙重稅費滑價續抱）」之顯著增益。

輸出檔案：
  - short_term_4slot_research_report.json
  - short_term_4slot_chart.png

使用方式：
  .\.venv\Scripts\python.exe -u short_term_4slot_research.py
"""

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import datetime
import json
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import robustness_audit as ra
import walkforward_10y_3factor_eval as wf

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "backtest_cache"
OUT_JSON = BASE_DIR / "short_term_4slot_research_report.json"
OUT_CHART = BASE_DIR / "short_term_4slot_chart.png"

INITIAL_CAPITAL = 100000.0
TARGET_SLOTS = 4                 # 穩定補滿 4 檔股票（4 × 25,000 元 = 100,000 元）
BUY_FEE = 0.001425               # 保守採用法定全額手續費率（不預設打折），零股低消 1 元
SELL_FEE = 0.001425
MIN_FEE_TWD = 1.0
STOCK_TAX = 0.003
SLIPPAGE_ONE_WAY = 0.0020        # 盤中零股保守單邊滑價 0.20%（來回總摩擦約 0.985%）
GAP_ABORT_PCT = 0.030            # 隔日開盤跳空 > +3.0% 放棄不追
CLOSE_SL_PCT = -0.07             # 收盤跌破 -7% 觸發，嚴格於 T+1 開盤承受隔夜跳空與滑價停損出場
HOLD_DAYS = 7                    # 基準持有 7 個交易日於隔日開盤結算（或續榜免摩擦展期）
MIN_AVG_VAL_20 = 150_000_000.0   # 20 日均成交額 >= 1.5 億元
MAX_PAIR_CORR = 0.70             # 60 日日報酬相關係數上限 0.70（確保 4 檔分散於不同族群）
RF_ANNUAL = 0.015


def load_or_build_full_ohlcv_10y(universe_size: int = 350, refresh: bool = False) -> tuple[dict[str, pd.DataFrame], dict]:
    """載入 350 檔含 High/Low 與雙軌價格之 10 年面板"""
    c_path = CACHE_DIR / f"full_ohlcv_10y_n{universe_size}.pkl"
    m_path = CACHE_DIR / f"full_ohlcv_10y_n{universe_size}.json"
    if not refresh and c_path.exists() and m_path.exists():
        return pd.read_pickle(c_path), json.loads(m_path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"找不到快取 {c_path}")


def sanitize_corporate_action_splits(panels: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """修復 Yahoo Finance 未回溯調整之停牌面額分拆／減資斷層（prev_Volume == 0 且隔日開盤斷層 > 22%）。
    僅校正還原序列 Close/Open/High/Low 以消除假暴跌/假暴漲，保留 RawClose/RawOpen 供真實零股股數取整。
    """
    out = {k: df.copy() for k, df in panels.items()}
    c = out["Close"].to_numpy(dtype=float)
    o = out["Open"].to_numpy(dtype=float)
    h = out["High"].to_numpy(dtype=float)
    l = out["Low"].to_numpy(dtype=float)
    v = out["Volume"].to_numpy(dtype=float)
    cols = list(out["Close"].columns)
    dates = out["Close"].index
    fixed_events: list[dict] = []

    n_rows, n_cols = c.shape
    for j in range(n_cols):
        for t in range(2, n_rows):
            if np.isfinite(c[t - 1, j]) and c[t - 1, j] > 0 and np.isfinite(o[t, j]) and o[t, j] > 0:
                if (not np.isfinite(v[t - 1, j]) or v[t - 1, j] == 0.0) and abs(o[t, j] / c[t - 1, j] - 1.0) > 0.22:
                    ratio = float(o[t, j] / c[t - 1, j])
                    c[:t, j] *= ratio
                    o[:t, j] *= ratio
                    h[:t, j] *= ratio
                    l[:t, j] *= ratio
                    fixed_events.append({"ticker": cols[j], "date": dates[t].strftime("%Y-%m-%d"), "adj_factor": round(ratio, 4)})

    for k, arr in [("Close", c), ("Open", o), ("High", h), ("Low", l)]:
        out[k] = pd.DataFrame(arr, index=dates, columns=cols)
    return out, fixed_events


def precompute_vectorized_signals_and_returns(
    panels: dict[str, pd.DataFrame],
    rev_panel: pd.DataFrame,
    chips: dict | None = None,
) -> dict:
    """全矩陣向量化預計算 9 組新舊短線原型（B, C, K, W, M, V, P 與舊版 T, D）及真實 T+1 7 日淨報酬"""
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
    rc = rc_df.to_numpy(dtype=float)
    ro = ro_df.to_numpy(dtype=float)
    v = v_df.to_numpy(dtype=float)

    ret1_df = c_df.pct_change()
    ret1 = ret1_df.to_numpy(dtype=float)
    # 無前視排除近 20 交易日內處於興櫃無漲跌幅限制或新股首五日（單日振幅 > 11.5%）之異常期
    unbounded_20d = (ret1_df.abs() > 0.115).rolling(20, min_periods=1).max().fillna(0.0).to_numpy(dtype=float) > 0.5

    ret5 = (c_df / c_df.shift(5) - 1.0).to_numpy(dtype=float)
    ma10_df = c_df.rolling(10).mean()
    ma10_prev = ma10_df.shift(1).to_numpy(dtype=float)
    ma20 = c_df.rolling(20).mean().to_numpy(dtype=float)
    ma60 = c_df.rolling(60).mean().to_numpy(dtype=float)

    avg_val_20 = tv_df.rolling(20).mean().to_numpy(dtype=float)
    avg_val_60 = tv_df.rolling(60).mean().to_numpy(dtype=float)
    avg_vol_20 = v_df.rolling(20).mean().to_numpy(dtype=float)

    mom60 = (c_df / c_df.shift(60) - 1.0).to_numpy(dtype=float)
    mom120 = (c_df / c_df.shift(120) - 1.0).to_numpy(dtype=float)
    bias60 = (c_df / c_df.rolling(60).mean() - 1.0).to_numpy(dtype=float)

    high20_prev = h_df.rolling(20).max().shift(1).to_numpy(dtype=float)
    high10_prev = h_df.rolling(10).max().shift(1).to_numpy(dtype=float)
    low_prev = l_df.shift(1).to_numpy(dtype=float)
    low2_prev = l_df.rolling(2).min().shift(1).to_numpy(dtype=float)

    prev_c_df = c_df.shift(1)
    tr_df = np.maximum(h_df - l_df, np.maximum((h_df - prev_c_df).abs(), (l_df - prev_c_df).abs()))
    vcp_ratio = (tr_df.rolling(5).mean() / tr_df.rolling(20).mean().replace(0.0, np.nan)).to_numpy(dtype=float)
    range10_prev = ((h_df.rolling(10).max().shift(1) / l_df.rolling(10).min().shift(1).replace(0.0, np.nan)) - 1.0).to_numpy(dtype=float)

    delta = c_df.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    rs2 = gain.ewm(alpha=0.5, adjust=False, min_periods=2).mean() / loss.ewm(alpha=0.5, adjust=False, min_periods=2).mean().replace(0.0, np.nan)
    rsi2_prev = (100.0 - (100.0 / (1.0 + rs2))).fillna(50.0).shift(1).to_numpy(dtype=float)

    r2_60 = np.nan_to_num(ra.compute_rolling_r2_60(np.log(c_df.where(c_df > 0))).to_numpy(dtype=float), nan=0.0)
    rev = rev_panel.reindex(index=dates, columns=cols).to_numpy(dtype=float)

    log_r0 = np.log(c_df["0050.TW"] / c_df["0050.TW"].shift(1))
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

        rev_ok = (~np.isfinite(rev)) | (rev > 0.0)
        rev_clipped = np.clip(np.nan_to_num(rev, nan=0.0), -20.0, 150.0)
        m120_safe = np.where(np.isfinite(mom120), mom120, mom60)
        # 對齊長線 v4.4 經 10 年 500 檔驗證之品質動能核心（25% Trend R² 乘數）
        qual_mom = (0.65 * mom60 + 0.35 * m120_safe) * (0.75 + 0.25 * r2_60)

        masks: dict[str, np.ndarray] = {}
        scores: dict[str, np.ndarray] = {}

        # Tier 1 - B: 強勢龍頭帶量創 20 日新高
        masks["B"] = base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.20) & np.isfinite(high20_prev) & (c > high20_prev) & (vol_ratio >= 1.8) & (ret1 >= 0.02) & (ret1 <= 0.085) & (bias60 <= 0.25)
        scores["B"] = 100.0 + mom60 * 45.0 + vol_ratio * 4.5

        # Tier 2 - C: 強勢多頭回測 10 日線紅 K 反轉
        masks["C"] = base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.20) & np.isfinite(low_prev) & np.isfinite(ma10_prev) & (low_prev <= ma10_prev) & (c > o) & (ret1 >= 0.015) & (ret1 <= 0.07) & (bias60 <= 0.22)
        scores["C"] = 96.0 + mom60 * 45.0 + r2_60 * 10.0

        # Tier 3 - K: 強勢多頭極短線超跌 RSI(2) < 25 止跌紅 K 反轉
        masks["K"] = base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.18) & rev_ok & np.isfinite(rsi2_prev) & (rsi2_prev < 25.0) & (c > o) & (ret1 >= 0.008) & (ret1 <= 0.065) & (bias60 <= 0.22)
        scores["K"] = 92.0 + mom60 * 40.0 + (25.0 - rsi2_prev) * 0.30

        # 候選對照 - W: 強勢股五日淺回檔（ret5 <= 0%）
        masks["W"] = base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.15) & rev_ok & np.isfinite(ret5) & (ret5 <= 0.0) & (ret1 >= -0.05) & (ret1 <= 0.045) & (bias60 <= 0.22)
        scores["W"] = 88.0 + qual_mom * 70.0 + rev_clipped * 0.10

        # Tier 4 - M: 品質動能營收領頭羊（高覆蓋率第 4 倉補滿引擎，單獨滿 4 檔率達 99.7%）
        masks["M"] = base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.0) & rev_ok
        scores["M"] = 75.0 + qual_mom * 85.0 + rev_clipped * 0.12

        # 其他對照候選 V（VCP 收斂突破 10 日高）與 P（20MA 支撐反彈）
        tight = (np.isfinite(vcp_ratio) & (vcp_ratio <= 0.90)) | (np.isfinite(range10_prev) & (range10_prev <= 0.12))
        masks["V"] = base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.12) & rev_ok & tight & np.isfinite(high10_prev) & (c > high10_prev) & (vol_ratio >= 1.25) & (ret1 >= 0.012) & (ret1 <= 0.075) & (bias60 <= 0.22)
        scores["V"] = 86.0 + mom60 * 35.0 + r2_60 * 15.0 + vol_ratio * 3.0

        masks["P"] = base_elig & (c > ma20) & (ma20 > ma60) & (mom60 > 0.15) & rev_ok & np.isfinite(low2_prev) & (low2_prev <= ma20 * 1.015) & (c >= ma20) & (c > o) & (ret1 >= 0.010) & (ret1 <= 0.065) & (bias60 <= 0.20)
        scores["P"] = 84.0 + mom60 * 35.0 + r2_60 * 12.0

        chip_pass = np.ones_like(c, dtype=bool)
        chip_bonus = np.zeros_like(c, dtype=float)
        if chips:
            dt1 = chips["dt_ratio_1d"].reindex(index=dates, columns=cols).to_numpy(dtype=float)
            lf5 = chips["lend_fee_5d"].reindex(index=dates, columns=cols).to_numpy(dtype=float)
            fi5 = chips["fi_ratio_5d"].reindex(index=dates, columns=cols).to_numpy(dtype=float)
            it5 = chips["it_ratio_5d"].reindex(index=dates, columns=cols).to_numpy(dtype=float)
            it_days = chips["it_buy_days_5d"].reindex(index=dates, columns=cols).to_numpy(dtype=float)
            inst5 = chips["inst_ratio_5d"].reindex(index=dates, columns=cols).to_numpy(dtype=float)

            # 對齊實盤三重籌碼防雷：當沖比 < 45%、5 日借券費率 < 3.0%、排除外資單邊大倒貨且投信未承接股
            chip_pass = (
                ((~np.isfinite(dt1)) | (dt1 < 45.0))
                & ((~np.isfinite(lf5)) | (lf5 < 3.0))
                & (~(np.isfinite(fi5) & (fi5 < -5.0) & ((~np.isfinite(inst5)) | (inst5 < -1.0))))
            )
            chip_bonus = np.where(np.isfinite(fi5) & (fi5 > 0), 1.5, 0.0)

            # 舊版 v1 已淘汰之負期望對照組 T（投信連買剛啟動）與 D（投信買超順勢）
            masks["T"] = base_elig & (c > ma20) & np.isfinite(it_days) & (it_days >= 3.0) & np.isfinite(it5) & (it5 >= 1.5) & (bias60 <= 0.22)
            scores["T"] = 72.0 + np.clip(np.nan_to_num(it5, nan=0.0), 0.0, 20.0) * 1.2 + mom60 * 15.0

            masks["D"] = base_elig & (c > ma20) & (ma20 > ma60) & np.isfinite(it5) & (it5 > 0.3) & (bias60 <= 0.22)
            scores["D"] = 68.0 + np.clip(np.nan_to_num(it5, nan=0.0), 0.0, 20.0) * 1.0 + mom60 * 15.0

    # 歷史當下近 60 日均成交額 Top 200 動態入池矩陣（供 10 年期去存活者偏差檢定）
    n_rows, n_cols = c.shape
    pit_top200 = np.zeros((n_rows, n_cols), dtype=bool)
    for i in range(60, n_rows):
        row_v = np.where(sat_mask_1d & np.isfinite(avg_val_60[i]), avg_val_60[i], -1.0)
        if int((row_v > 0).sum()) <= 200:
            pit_top200[i] = row_v > 0
        else:
            top_idx = np.argpartition(row_v, -200)[-200:]
            pit_top200[i, top_idx] = True

    # 預先向量化計算每個 (t, j) 於 t+1 開盤進場、收盤跌破 -7% 於隔日開盤停損、滿 7 日隔日開盤出場之真實淨報酬
    fwd_net_ret = np.full((n_rows, n_cols), np.nan, dtype=float)
    max_t = n_rows - HOLD_DAYS - 2
    if max_t > 80:
        ent_o = o[1 : max_t + 1]
        ent_v = v[1 : max_t + 1]
        sig_c = c[:max_t]
        with np.errstate(divide="ignore", invalid="ignore"):
            valid_entry = np.isfinite(ent_o) & (ent_o > 0) & (ent_v > 0) & np.isfinite(sig_c) & (sig_c > 0) & ((ent_o / sig_c - 1.0) <= GAP_ABORT_PCT)
            buy_p = ent_o * (1.0 + SLIPPAGE_ONE_WAY)
            def_ex_o = o[1 + HOLD_DAYS : max_t + 1 + HOLD_DAYS]
            def_ex_c = c[HOLD_DAYS : max_t + HOLD_DAYS]
            exit_p = np.where(np.isfinite(def_ex_o) & (def_ex_o > 0), def_ex_o, def_ex_c) * (1.0 - SLIPPAGE_ONE_WAY)
            stopped = np.zeros_like(valid_entry, dtype=bool)
            for k in range(1, HOLD_DAYS + 1):
                cl_k = c[k : max_t + k]
                hit = (~stopped) & valid_entry & np.isfinite(cl_k) & ((cl_k / buy_p - 1.0) <= CLOSE_SL_PCT)
                if np.any(hit):
                    nxt_o = o[k + 1 : max_t + k + 1]
                    st_px = np.where(np.isfinite(nxt_o) & (nxt_o > 0), nxt_o, cl_k) * (1.0 - SLIPPAGE_ONE_WAY)
                    exit_p = np.where(hit, st_px, exit_p)
                    stopped |= hit
            net_r = ((exit_p * (1.0 - SELL_FEE - STOCK_TAX)) / (buy_p * (1.0 + BUY_FEE))) - 1.0
            fwd_net_ret[:max_t] = np.where(valid_entry, net_r, np.nan)

    p0_arr = c[:, idx_0050]
    m60_0_arr = ma60[:, idx_0050]
    with np.errstate(invalid="ignore"):
        gate_open = np.isfinite(p0_arr) & np.isfinite(m60_0_arr) & (p0_arr >= m60_0_arr) & (~(np.isfinite(vol10_0) & (vol10_0 >= 25.0)))

    return {
        "dates": dates, "cols": cols,
        "c": c, "o": o, "rc": rc, "ro": ro, "v": v, "ret1": ret1,
        "masks": masks, "scores": scores,
        "chip_pass": chip_pass, "chip_bonus": chip_bonus,
        "pit_top200": pit_top200, "fwd_net_ret": fwd_net_ret,
        "gate_open": gate_open,
    }


def eval_top4_and_raw_signals(vec: dict, archs: list[str], start_idx: int, split_date: str, use_pit: bool, use_chips: bool) -> dict:
    """同時評估各原型「全觸發樣本」與「每日雷達排序 Top-4 實選樣本」在 In-Sample 與 Out-of-Sample 之表現"""
    dates = vec["dates"]
    n_rows = len(dates)
    max_t = n_rows - HOLD_DAYS - 2
    u_mask = vec["pit_top200"] if use_pit else np.ones_like(vec["c"], dtype=bool)
    if use_chips:
        u_mask = u_mask & vec["chip_pass"]
    cb = vec["chip_bonus"] if use_chips else np.zeros_like(vec["c"])
    split_ts = pd.Timestamp(split_date)
    fwd = vec["fwd_net_ret"]

    def _summarize_arr(vals: np.ndarray) -> dict:
        if len(vals) == 0:
            return {"n": 0, "win_pct": 0.0, "pf": 0.0, "exp_pct": 0.0}
        w, ls = vals[vals > 0], vals[vals <= 0]
        pf = float(w.sum() / abs(ls.sum())) if (len(ls) > 0 and abs(ls.sum()) > 1e-9) else (9.99 if len(w) > 0 else 0.0)
        return {
            "n": int(len(vals)),
            "win_pct": round(float((vals > 0).mean() * 100.0), 1),
            "pf": round(pf, 2),
            "exp_pct": round(float(vals.mean() * 100.0), 2),
        }

    out: dict[str, dict] = {}
    for a in archs:
        is_top4: list[float] = []
        oos_top4: list[float] = []
        is_raw: list[float] = []
        oos_raw: list[float] = []
        open_d = 0
        active_d = 0
        fill4_d = 0

        for i in range(start_idx, max_t):
            if not vec["gate_open"][i]:
                continue
            open_d += 1
            js = np.flatnonzero(vec["masks"][a][i] & u_mask[i] & np.isfinite(fwd[i]))
            if len(js) == 0:
                continue
            active_d += 1
            if len(js) >= 4:
                fill4_d += 1
            raw_vals = fwd[i, js].tolist()
            sc = vec["scores"][a][i, js] + cb[i, js]
            top_js = js[np.argsort(sc)[::-1][:4]]
            top_vals = fwd[i, top_js].tolist()
            if dates[i] < split_ts:
                is_raw.extend(raw_vals)
                is_top4.extend(top_vals)
            else:
                oos_raw.extend(raw_vals)
                oos_top4.extend(top_vals)

        out[a] = {
            "active_day_pct": round(active_d / max(1, open_d) * 100.0, 1),
            "solo_fill4_pct": round(fill4_d / max(1, open_d) * 100.0, 1),
            "top4_all": _summarize_arr(np.array(is_top4 + oos_top4, dtype=float)),
            "top4_is": _summarize_arr(np.array(is_top4, dtype=float)),
            "top4_oos": _summarize_arr(np.array(oos_top4, dtype=float)),
            "raw_all": _summarize_arr(np.array(is_raw + oos_raw, dtype=float)),
        }
    return out


def simulate_4slot_portfolio(
    name: str,
    label_zh: str,
    priority_archs: list[str],
    vec: dict,
    start_idx: int,
    split_date: str,
    use_pit: bool,
    use_chips: bool,
    allow_rollover: bool = True,
) -> dict:
    """模擬 10 萬元分成 4 檔（4 × 2.5 萬）之真實零股帳本（T+1 開盤進場、T+1 開盤 -7% 停損、相關係數 <= 0.70 去重）"""
    dates = vec["dates"]
    c, o, ro, v, ret1 = vec["c"], vec["o"], vec["ro"], vec["v"], vec["ret1"]
    n_days = len(dates)
    u_mask = vec["pit_top200"] if use_pit else np.ones_like(c, dtype=bool)
    if use_chips:
        u_mask = u_mask & vec["chip_pass"]
    c_bonus = vec["chip_bonus"] if use_chips else np.zeros_like(c)

    cash = INITIAL_CAPITAL
    positions: dict[int, dict] = {}
    pending_entries: list[tuple[int, str]] = []
    pending_exits: dict[int, str] = {}
    trade_rets: list[tuple[pd.Timestamp, float, str]] = []
    eq_vals = np.full(n_days - start_idx, np.nan, dtype=float)

    gate_open_days = 0
    cand_4plus_days = 0
    cand_counts: list[int] = []
    slot_occ_counts: list[int] = []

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

        # 1) 開盤優先執行昨日收盤觸發之停損與到期出場
        for j in list(pending_exits.keys()):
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
            trade_rets.append((pos["entry_date"], (net / pos["cost_cash"]) - 1.0, pos["strat"]))

        # 2) 開盤執行昨日排定之新進訊號（最多補滿 4 檔）
        for j, stag in pending_entries:
            if len(positions) >= TARGET_SLOTS or j in positions:
                continue
            op_adj, op_raw, prev_c = o[idx, j], ro[idx, j], c[idx - 1, j]
            if not (np.isfinite(op_adj) and op_adj > 0 and np.isfinite(prev_c) and prev_c > 0 and v[idx, j] > 0):
                continue
            if (float(op_adj) / float(prev_c) - 1.0) > GAP_ABORT_PCT:
                continue
            curr_eq = cash + sum(p["units"] * float(o[idx, jj] if np.isfinite(o[idx, jj]) else c[idx - 1, jj]) for jj, p in positions.items())
            slot_budget = min(curr_eq / TARGET_SLOTS, cash * 0.995)
            if slot_budget < 4000.0:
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
                "strat": stag, "entry_idx": idx, "roll_idx": idx, "entry_date": dt,
                "entry_adj": buy_adj, "units": units, "cost_cash": tot_spend,
            }
        pending_entries = []

        # 3) 收盤掃描當日所有合格且去相關係數後之 Top 4 雷達榜單
        today_top4_set: set[int] = set()
        raw_cands: list[tuple[int, float, int, str]] = []
        if vec["gate_open"][idx] and idx < n_days - 1:
            gate_open_days += 1
            seen_j: set[int] = set()
            for tier_rank, arch in enumerate(priority_archs):
                m_row = vec["masks"][arch][idx] & u_mask[idx]
                for j in np.flatnonzero(m_row):
                    jj = int(j)
                    if jj in seen_j:
                        continue
                    seen_j.add(jj)
                    sc = float(vec["scores"][arch][idx, jj] + c_bonus[idx, jj])
                    raw_cands.append((-tier_rank, sc, jj, arch))

            raw_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            dedup_js: list[int] = []
            for _, _, jj, _ in raw_cands:
                if len(dedup_js) >= TARGET_SLOTS:
                    break
                if not _too_corr(jj, dedup_js, idx):
                    dedup_js.append(jj)
            today_top4_set = set(dedup_js)
            cand_counts.append(len(dedup_js))
            if len(dedup_js) >= TARGET_SLOTS:
                cand_4plus_days += 1
            slot_occ_counts.append(len(positions))

        # 4) 收盤估值與停損／7 日到期檢核（若開啟續榜免摩擦展期且標的仍在今日 Top 4，則不強制賣出再買回）
        pos_val = 0.0
        for j, pos in positions.items():
            px = c[idx, j]
            if np.isfinite(px) and px > 0:
                pos_val += pos["units"] * float(px)
                hold_d = idx - pos["roll_idx"] + 1
                if (float(px) / pos["entry_adj"] - 1.0) <= CLOSE_SL_PCT:
                    pending_exits[j] = "T+1開盤(-7%停損)"
                elif hold_d >= HOLD_DAYS:
                    if allow_rollover and (j in today_top4_set) and vec["gate_open"][idx]:
                        pos["roll_idx"] = idx
                    else:
                        pending_exits[j] = "滿7日結算"
        eq_vals[idx - start_idx] = cash + pos_val

        # 5) 針對空出之槽位排入明日 T+1 開盤新進標的（確保補滿 4 倉）
        if vec["gate_open"][idx] and idx < n_days - 1:
            staying_js = [j for j in positions if j not in pending_exits]
            free_slots = TARGET_SLOTS - len(staying_js)
            if free_slots > 0:
                for _, _, jj, arch in raw_cands:
                    if len(pending_entries) >= free_slots:
                        break
                    if jj in positions:
                        continue
                    if not _too_corr(jj, staying_js + [x[0] for x in pending_entries], idx):
                        pending_entries.append((jj, arch))

    eq_s = pd.Series(eq_vals, index=dates[start_idx:], name=name)
    years = max(0.1, (eq_s.index[-1] - eq_s.index[0]).days / 365.25)
    cagr = ((float(eq_s.iloc[-1]) / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0
    tot_ret = (float(eq_s.iloc[-1]) / INITIAL_CAPITAL - 1.0) * 100.0
    mdd = float((eq_s / eq_s.cummax() - 1.0).min() * 100.0)
    dr = eq_s.pct_change().dropna()
    rf_d = RF_ANNUAL / 252.0
    sharpe = (float((dr - rf_d).mean()) * 252.0) / (float(dr.std()) * np.sqrt(252.0)) if (len(dr) > 2 and dr.std() > 0) else 0.0

    split_ts = pd.Timestamp(split_date)

    def _tsum(sub):
        if not sub:
            return {"n": 0, "win_pct": 0.0, "pf": 0.0, "exp_pct": 0.0}
        arr = np.array([x[1] for x in sub], dtype=float)
        w, ls = arr[arr > 0], arr[arr <= 0]
        pf = float(w.sum() / abs(ls.sum())) if (len(ls) > 0 and abs(ls.sum()) > 1e-9) else 0.0
        return {"n": len(sub), "win_pct": round(float((arr > 0).mean() * 100.0), 1), "pf": round(pf, 2), "exp_pct": round(float(arr.mean() * 100.0), 2)}

    by_strat: dict[str, list[float]] = {}
    for _, r_net, st in trade_rets:
        by_strat.setdefault(st, []).append(r_net)
    strat_mix = {k: {"n": len(v), "exp_pct": round(float(np.mean(v) * 100.0), 2)} for k, v in by_strat.items()}

    return {
        "name": name,
        "label_zh": label_zh,
        "archetypes": priority_archs,
        "allow_rollover": allow_rollover,
        "years": round(years, 2),
        "cagr_pct": round(cagr, 2),
        "total_return_pct": round(tot_ret, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe": round(sharpe, 2),
        "fill_4slot_rate_pct": round(cand_4plus_days / max(1, gate_open_days) * 100.0, 1),
        "avg_daily_cands": round(float(np.mean(cand_counts)) if cand_counts else 0.0, 2),
        "avg_active_slots": round(float(np.mean(slot_occ_counts)) if slot_occ_counts else 0.0, 2),
        "all_trades": _tsum(trade_rets),
        "in_sample": _tsum([x for x in trade_rets if x[0] < split_ts]),
        "out_of_sample": _tsum([x for x in trade_rets if x[0] >= split_ts]),
        "strategy_mix": strat_mix,
        "equity_series": eq_s,
    }


def main():
    t0 = time.time()
    panels_raw, meta_10y = load_or_build_full_ohlcv_10y(universe_size=350, refresh=False)
    panels_10y, fixed_splits = sanitize_corporate_action_splits(panels_raw)
    print(f"已自動校正 Yahoo 未回溯停牌面額分拆／減資斷層共 {len(fixed_splits)} 件：{fixed_splits}")

    cal_10y = panels_10y["Close"].index
    tks_10y = list(panels_10y["Close"].columns)
    rev_10y = wf.fetch_or_load_monthly_revenue(tks_10y, cal_10y, refresh=False)

    # 1. 載入 Top 200 × 4 年完整 FinMind 籌碼快取（對齊實盤 POOL_SIZE = 200）
    chip_path_200 = CACHE_DIR / "finmind_chips_4y_n200.pkl"
    chip_path = chip_path_200 if chip_path_200.exists() else (CACHE_DIR / "finmind_chips_4y_n120.pkl")
    with open(chip_path, "rb") as f:
        chips_4y = pickle.load(f)
    chip_tks = ["0050.TW"] + [t for t in chips_4y["it_ratio_5d"].columns if t in panels_10y["Close"].columns]
    panels_4y = {k: df[chip_tks] for k, df in panels_10y.items()}

    vec_4y = precompute_vectorized_signals_and_returns(panels_4y, rev_10y[chip_tks], chips=chips_4y)
    start_4y = max(130, int(cal_10y.searchsorted(pd.Timestamp("2022-10-03"))))

    archs_4y = ["B", "C", "K", "W", "M", "V", "P", "T", "D"]
    print(f"\n================ [實驗 1] 4 年期 Top-{len(chip_tks)-1} 含雙防雷（當沖<45%＋借券<3%）9 組新舊原型 Top-4 實選檢定 ================")
    sig_4y = eval_top4_and_raw_signals(vec_4y, archs_4y, start_idx=start_4y, split_date="2025-01-01", use_pit=False, use_chips=True)
    for a in archs_4y:
        d = sig_4y[a]
        print(
            f"  原型 {a} | 活躍日 {d['active_day_pct']:5.1f}% (單獨滿4檔 {d['solo_fill4_pct']:5.1f}%) "
            f"| Top4 全期 n={d['top4_all']['n']:4d}, 勝率 {d['top4_all']['win_pct']:4.1f}%, PF {d['top4_all']['pf']:.2f} ({d['top4_all']['exp_pct']:+.2f}%) "
            f"| IS(22-24): PF {d['top4_is']['pf']:.2f} ({d['top4_is']['exp_pct']:+.2f}%) "
            f"| OOS(25-26): PF {d['top4_oos']['pf']:.2f} ({d['top4_oos']['exp_pct']:+.2f}%)"
        )

    combos_4y = [
        ("Legacy_BCTD_v1", "舊版 v1 基準｜B + C + 負期望 T/D 湊滿 4 檔（7日強制換倉）", ["B", "C", "T", "D"], False),
        ("Only_BC_v2", "前版 v2 精粹｜僅用 B + C（常不滿 4 檔，日均僅 1.25 檔）", ["B", "C"], False),
        ("Pulse4_BCKW", "四脈衝事件組｜B + C + K(RSI2反轉) + W(五日淺回檔)", ["B", "C", "K", "W"], False),
        ("v3_BCKM_Strict7D", "新版 v3 四象限｜B + C + K + M(品質動能領頭羊)｜嚴苛 7 日強制賣買壓力測試", ["B", "C", "K", "M"], False),
        ("v3_BCKM_Roll", "新版 v3 實盤採用版｜B + C + K + M 四象限滿編 ＋ Top4 續榜免摩擦展期", ["B", "C", "K", "M"], True),
    ]

    print("\n================ [實驗 2] 4 年期 Top-200 雙防雷「4 檔滿編（4×2.5 萬）」投資組合對照（IS: 22-24 vs OOS: 25-26）================")
    port_4y_results = []
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.4, 7.4), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2.25, 1.0]})
    chart_meta = [
        ("#94a3b8", 1.6, "--", "Legacy v1: B+C+T+D (Neg-Exp T/D Padding)"),
        ("#64748b", 1.9, "-",  "Prev v2: Only B+C (4-Slot Fill Only 8.4%)"),
        ("#0ea5e9", 1.9, "-",  "Pulse-4: B+C+K+W (4-Slot Fill 34.4%, Low MDD)"),
        ("#f59e0b", 1.8, "-.", "New v3 Strict-7D: B+C+K+M (Forced 7D Churn)"),
        ("#dc2626", 2.8, "-",  "New v3 Production: B+C+K+M (99.8% 4-Slot Fill + Top4 Rollover)"),
    ]

    for i, (cname, clabel, arch_list, allow_roll) in enumerate(combos_4y):
        res = simulate_4slot_portfolio(cname, clabel, arch_list, vec_4y, start_idx=start_4y, split_date="2025-01-01", use_pit=False, use_chips=True, allow_rollover=allow_roll)
        port_4y_results.append({k: v for k, v in res.items() if k != "equity_series"})
        eq = res["equity_series"]
        dd = (eq / eq.cummax() - 1.0) * 100.0
        col, lw, ls, eng_lbl = chart_meta[i]
        ax1.plot(
            eq.index, eq.values,
            label=f"{eng_lbl} | Fill4 {res['fill_4slot_rate_pct']:.1f}% | CAGR {res['cagr_pct']:+.1f}% | MDD {res['mdd_pct']:.1f}% | Sh {res['sharpe']:.2f}",
            color=col, linewidth=lw, linestyle=ls,
        )
        ax2.plot(dd.index, dd.values, color=col, linewidth=max(1.2, lw - 0.6), linestyle=ls)
        print(
            f"  {cname:<17} | 每日滿4檔率 {res['fill_4slot_rate_pct']:5.1f}% (日均 {res['avg_daily_cands']:.2f}檔/持倉 {res['avg_active_slots']:.2f}倉) "
            f"| CAGR {res['cagr_pct']:+6.2f}% | MDD {res['mdd_pct']:6.2f}% | Sh {res['sharpe']:.2f} "
            f"| 全期 PF {res['all_trades']['pf']:.2f} ({res['all_trades']['exp_pct']:+.2f}%) "
            f"| IS PF {res['in_sample']['pf']:.2f} | OOS PF {res['out_of_sample']['pf']:.2f} ({res['out_of_sample']['exp_pct']:+.2f}%)"
        )

    ax1.set_facecolor("#f8fafc")
    ax1.axhline(INITIAL_CAPITAL, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax1.axvline(pd.Timestamp("2025-01-01"), color="#0f766e", linestyle="--", linewidth=1.2, alpha=0.75)
    ax1.text(pd.Timestamp("2025-01-12"), INITIAL_CAPITAL * 1.05, "Pure Out-of-Sample (2025-2026) ->", fontsize=8.8, color="#0f766e", fontweight="bold")
    ax1.set_title("Taiwan Top-200 4-Slot Short-Term Strategy Validation (T+1 Open Entry & -7% SL, 0.20% Slippage, Chip-Guarded)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Portfolio Equity (TWD)")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.2, framealpha=0.94)

    ax2.set_facecolor("#f8fafc")
    ax2.axvline(pd.Timestamp("2025-01-01"), color="#0f766e", linestyle="--", linewidth=1.2, alpha=0.75)
    ax2.set_ylabel("Drawdown (%)")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT_CHART, dpi=150)
    plt.close(fig)

    # 2. 10 年期（2017–2026，350 檔母體 -> 動態時點 Top 200 無籌碼極端長週期壓力測試）
    vec_10y = precompute_vectorized_signals_and_returns(panels_10y, rev_10y, chips=None)
    archs_10y = ["B", "C", "K", "W", "M"]
    sig_10y = eval_top4_and_raw_signals(vec_10y, archs_10y, start_idx=130, split_date="2024-01-01", use_pit=True, use_chips=False)

    print(f"\n================ [實驗 3] 10 年期（2017–2026，母體 {meta_10y['universe_loaded']} -> 動態時點 Top 200 無籌碼防雷壓力測試）================")
    port_10y_results = []
    for cname, clabel, arch_list, allow_roll in [
        ("Only_BC_10Y", "前版 v2｜僅 B + C（10年無籌碼）", ["B", "C"], False),
        ("v3_BCKM_7D_10Y", "新版 v3｜B + C + K + M（7日強制換倉，10年無籌碼）", ["B", "C", "K", "M"], False),
        ("v3_BCKM_Roll_10Y", "新版 v3｜B + C + K + M（Top4 續榜免摩擦展期，10年無籌碼）", ["B", "C", "K", "M"], True),
    ]:
        res10 = simulate_4slot_portfolio(cname, clabel, arch_list, vec_10y, start_idx=130, split_date="2024-01-01", use_pit=True, use_chips=False, allow_rollover=allow_roll)
        port_10y_results.append({k: v for k, v in res10.items() if k != "equity_series"})
        print(
            f"  {res10['name']:<17} | 每日滿4檔率 {res10['fill_4slot_rate_pct']:5.1f}% (日均 {res10['avg_daily_cands']:.2f}檔/持倉 {res10['avg_active_slots']:.2f}倉) "
            f"| 10Y CAGR {res10['cagr_pct']:+6.2f}% | MDD {res10['mdd_pct']:6.2f}% | Sh {res10['sharpe']:+.2f} "
            f"| IS(17-23) PF {res10['in_sample']['pf']:.2f} | OOS(24-26) PF {res10['out_of_sample']['pf']:.2f} ({res10['out_of_sample']['exp_pct']:+.2f}%)"
        )

    payload = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "sanitized_corporate_splits": fixed_splits,
        "universe_4y_chip_guarded": len(chip_tks) - 1,
        "universe_10y_total": meta_10y["universe_loaded"],
        "signal_level_4y_top200_chip_guarded": sig_4y,
        "signal_level_10y_pit200": sig_10y,
        "portfolio_4slot_4y_chip_guarded": port_4y_results,
        "portfolio_4slot_10y_pit200": port_10y_results,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n全向量化 v3.0 四象限 4 檔滿編實證完成（耗時 {time.time() - t0:.1f} 秒）：已輸出 {OUT_JSON.name} 與 {OUT_CHART.name}")


if __name__ == "__main__":
    main()
