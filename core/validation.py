"""防過度擬合與去重複抽樣之量化回測統計驗證工具（core/validation.py）。

借鏡 Marcos López de Prado《Advances in Financial Machine Learning》(AFML)
與開源社群（purged-cross-validation / cpcv-sklearn / Bailey et al. 2014, 2017）方法論，
解決「資料重複抽樣、重疊視窗膨脹勝率、反覆窺視同一 OOS 導致過度樂觀」等問題：

  1. 非重疊事件去重（purge_overlapping_signals）：
     同一檔股票在持倉視窗（hold_days + embargo）內重複觸發訊號時，強制冷卻去重，
     避免多頭連漲 5 天被重複計成 5 筆獨立勝場而虛增勝率與 Profit Factor。
  2. 企業行動與異常斷層清理（sanitize_price_panels）：
     修復 Yahoo Finance 未回溯調整之停牌面額分拆／減資斷層，並拒絕 Open=Close 前視回填。
  3. 機率夏普比率（PSR）與平減夏普比率（Deflated Sharpe Ratio, DSR）：
     校正偏態、峰態、樣本長度與「多組參數嘗試次數（Multiple Testing）」帶來的選擇偏誤。
  4. 組合淨化交叉驗證（Combinatorial Purged Cross-Validation, CPCV）與
     回測過度擬合機率（Probability of Backtest Overfitting, PBO）：
     將完整歷史切為 S 個區塊（含前後 embargo 淨化帶），窮舉所有 C(S, S/2) 訓練／測試組合，
     直接衡量「樣本內最佳參數在未見樣本外落到中位數以下」的機率（PBO 越低越穩健）。
  5. 區塊拔靴法信賴區間（Circular Block Bootstrap）：
     保留報酬序列自相關性，估計 CAGR / Sharpe / MDD 之 95% 信賴區間。
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

EULER_MASCHERONI = 0.5772156649015329


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam 高精度標準常態分位數反函數（免依賴 scipy）。"""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = [
        -3.969683028665376e01, 2.209460984245205e02,
        -2.759285104469687e02, 1.383577518672690e02,
        -3.066479806614716e01, 2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01, 1.615858368580409e02,
        -1.556989798598866e02, 6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e00, -2.549732539343734e00,
        4.374664141464968e00, 2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    ]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def compute_annualized_sharpe(daily_returns: pd.Series | np.ndarray, rf_annual: float = 0.015) -> float:
    """計算扣除無風險利率之年化夏普比率。"""
    arr = np.asarray(daily_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 5:
        return 0.0
    excess = arr - (rf_annual / 252.0)
    sd = float(np.std(excess, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(np.mean(excess) / sd * math.sqrt(252.0))


def probabilistic_sharpe_ratio(
    daily_returns: pd.Series | np.ndarray,
    benchmark_sr_annual: float = 0.0,
    rf_annual: float = 0.015,
) -> float:
    """機率夏普比率 PSR(SR*)：考慮樣本長度、偏態與峰態，計算真實 Sharpe > benchmark 之機率。"""
    arr = np.asarray(daily_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 10:
        return 0.0
    excess = arr - (rf_annual / 252.0)
    mu = float(np.mean(excess))
    sd = float(np.std(excess, ddof=1))
    if sd <= 1e-12:
        return 0.0

    sr_d = mu / sd
    sr_star_d = benchmark_sr_annual / math.sqrt(252.0)
    z = (excess - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    denom_sq = 1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d ** 2)
    if denom_sq <= 1e-12:
        return 0.0
    stat = (sr_d - sr_star_d) * math.sqrt(max(1.0, n - 1.0)) / math.sqrt(denom_sq)
    return float(_norm_cdf(stat))


def expected_max_sharpe(n_trials: int, sr_std_annual: float) -> float:
    """多重檢定下（嘗試 N 組參數），純運氣可達到的預期最大年化 Sharpe 門檻（Bailey & López de Prado 2014）。"""
    if n_trials <= 1 or sr_std_annual <= 0:
        return 0.0
    z1 = _norm_ppf(1.0 - 1.0 / n_trials)
    z2 = _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(sr_std_annual * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))


def deflated_sharpe_ratio(
    daily_returns: pd.Series | np.ndarray,
    n_trials: int,
    trial_sharpes_annual: list[float] | np.ndarray | None = None,
    rf_annual: float = 0.015,
) -> dict[str, float]:
    """平減夏普比率（DSR）：針對多重參數測試校正後的顯著性檢定。"""
    sr_obs = compute_annualized_sharpe(daily_returns, rf_annual=rf_annual)
    if trial_sharpes_annual is not None and len(trial_sharpes_annual) >= 2:
        arr_sr = np.asarray(trial_sharpes_annual, dtype=float)
        arr_sr = arr_sr[np.isfinite(arr_sr)]
        sr_std = float(np.std(arr_sr, ddof=1)) if len(arr_sr) >= 2 else 0.35
    else:
        sr_std = 0.35  # 保守預設跨試驗 Sharpe 標準差

    sr_thresh = expected_max_sharpe(max(1, int(n_trials)), sr_std)
    dsr_prob = probabilistic_sharpe_ratio(daily_returns, benchmark_sr_annual=sr_thresh, rf_annual=rf_annual)
    return {
        "observed_sharpe": round(sr_obs, 3),
        "n_trials": int(max(1, n_trials)),
        "trial_sr_std": round(sr_std, 3),
        "expected_max_sr_null": round(sr_thresh, 3),
        "dsr_probability": round(dsr_prob, 4),
    }


def purge_overlapping_signals(
    events: list[dict],
    cooldown_bars: int,
    ticker_key: str = "ticker",
    bar_idx_key: str = "bar_idx",
) -> list[dict]:
    """非重疊事件去重：同一檔標的在持有／冷卻視窗（cooldown_bars）內僅保留首筆獨立訊號。

    避免強勢股連續 5 天觸發訊號時，被重複抽樣成 5 筆高度重疊的假獨立交易而膨脹勝率與 PF。
    """
    ordered = sorted(events, key=lambda x: (int(x[bar_idx_key]), str(x[ticker_key])))
    last_bar_by_ticker: dict[str, int] = {}
    kept: list[dict] = []
    for ev in ordered:
        tk = str(ev[ticker_key])
        b = int(ev[bar_idx_key])
        prev = last_bar_by_ticker.get(tk)
        if prev is not None and (b - prev) <= cooldown_bars:
            continue
        last_bar_by_ticker[tk] = b
        kept.append(ev)
    return kept


def compute_cpcv_pbo(
    daily_returns_by_variant: dict[str, pd.Series],
    n_blocks: int = 6,
    embargo_bars: int = 10,
    rf_annual: float = 0.015,
) -> dict:
    """組合淨化交叉驗證（CPCV）與回測過度擬合機率（PBO，Bailey et al. 2017）。

    參數：
      - daily_returns_by_variant: {變體名稱: 對齊日報酬 Series}
      - n_blocks: 偶數區塊數（預設 6，共 C(6,3)=20 組對稱訓練／測試切分；8 則 C(8,4)=70 組）
      - embargo_bars: 訓練集與測試集交界處前後剔除之淨化交易日數，杜絕跨切分自相關洩漏

    回傳：
      pbo（過擬合機率，越低越好，<0.35 屬穩健）、logit 分布、各變體被選為 IS 最佳之次數與對應 OOS 表現。
    """
    if n_blocks < 4 or n_blocks % 2 != 0:
        raise ValueError("n_blocks 必須為 >= 4 的偶數（例如 6 或 8）。")
    names = list(daily_returns_by_variant.keys())
    if len(names) < 2:
        raise ValueError("至少需要 2 個策略變體才能計算 PBO。")

    df = pd.DataFrame({k: v for k, v in daily_returns_by_variant.items()}).dropna(how="all").fillna(0.0)
    n_rows = len(df)
    if n_rows < n_blocks * (embargo_bars + 20):
        raise ValueError(f"樣本長度 {n_rows} 不足以進行 {n_blocks} 區塊（含 {embargo_bars} 日淨化）CPCV。")

    arr = df.to_numpy(dtype=float)  # (T, M)
    block_edges = np.linspace(0, n_rows, n_blocks + 1, dtype=int)
    block_slices = [(int(block_edges[i]), int(block_edges[i + 1])) for i in range(n_blocks)]

    half = n_blocks // 2
    combos = list(itertools.combinations(range(n_blocks), half))
    logits: list[float] = []
    oos_ranks: list[float] = []
    selected_oos_sharpes: list[float] = []
    selected_is_sharpes: list[float] = []
    winner_counts: dict[str, int] = {name: 0 for name in names}

    for is_blocks in combos:
        is_set = set(is_blocks)
        oos_blocks = [b for b in range(n_blocks) if b not in is_set]

        # 建立訓練與測試遮罩，在每個相鄰不同切分邊界施加 embargo_bars 淨化帶
        is_mask = np.zeros(n_rows, dtype=bool)
        oos_mask = np.zeros(n_rows, dtype=bool)
        for b_idx, (s, e) in enumerate(block_slices):
            if b_idx in is_set:
                is_mask[s:e] = True
            else:
                oos_mask[s:e] = True

        # 淨化相鄰跨切分邊界（保護訓練集不洩漏到測試集，測試集開頭亦清除前段持倉殘留）
        for b_idx in range(n_blocks - 1):
            b_left_is = b_idx in is_set
            b_right_is = (b_idx + 1) in is_set
            if b_left_is != b_right_is:
                boundary = block_slices[b_idx][1]
                p_start = max(0, boundary - embargo_bars)
                p_end = min(n_rows, boundary + embargo_bars)
                is_mask[p_start:p_end] = False
                oos_mask[p_start:p_end] = False

        is_mat = arr[is_mask]
        oos_mat = arr[oos_mask]
        if len(is_mat) < 20 or len(oos_mat) < 20:
            continue

        is_srs = np.array([compute_annualized_sharpe(is_mat[:, j], rf_annual) for j in range(len(names))])
        oos_srs = np.array([compute_annualized_sharpe(oos_mat[:, j], rf_annual) for j in range(len(names))])

        best_j = int(np.argmax(is_srs))
        winner_counts[names[best_j]] += 1
        selected_is_sharpes.append(float(is_srs[best_j]))
        selected_oos_sharpes.append(float(oos_srs[best_j]))

        # 計算 IS 冠軍在 OOS 的相對排名 w_bar in (0, 1)
        order = np.argsort(oos_srs)
        rank_pos = int(np.where(order == best_j)[0][0]) + 1  # 1..M
        w_bar = rank_pos / (len(names) + 1.0)
        oos_ranks.append(w_bar)
        logits.append(math.log(w_bar / (1.0 - w_bar)))

    n_valid = len(logits)
    if n_valid == 0:
        return {"pbo": 1.0, "n_splits": 0}

    pbo = float(np.mean(np.array(logits) <= 0.0))
    return {
        "n_blocks": n_blocks,
        "embargo_bars": embargo_bars,
        "n_splits": n_valid,
        "pbo": round(pbo, 4),
        "pbo_pct": round(pbo * 100.0, 1),
        "median_logit": round(float(np.median(logits)), 3),
        "mean_selected_is_sharpe": round(float(np.mean(selected_is_sharpes)), 3),
        "mean_selected_oos_sharpe": round(float(np.mean(selected_oos_sharpes)), 3),
        "oos_neg_sharpe_pct": round(float(np.mean(np.array(selected_oos_sharpes) <= 0.0) * 100.0), 1),
        "winner_counts": {k: v for k, v in winner_counts.items() if v > 0},
    }


def block_bootstrap_ci(
    daily_returns: pd.Series | np.ndarray,
    block_size: int = 10,
    n_boot: int = 500,
    rf_annual: float = 0.015,
    seed: int = 42,
) -> dict[str, list[float]]:
    """圓形區塊拔靴法（Circular Block Bootstrap）：估計 CAGR、Sharpe、MDD 的 95% 信賴區間。"""
    arr = np.asarray(daily_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < block_size * 3:
        return {"cagr_ci95": [0.0, 0.0], "sharpe_ci95": [0.0, 0.0], "mdd_ci95": [0.0, 0.0]}

    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_size)
    cagrs = np.empty(n_boot, dtype=float)
    sharpes = np.empty(n_boot, dtype=float)
    mdds = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block_size)) % n for s in starts])[:n]
        sample = arr[idx]
        eq = np.cumprod(1.0 + sample)
        years = max(0.1, n / 252.0)
        cagrs[b] = (eq[-1] ** (1.0 / years) - 1.0) * 100.0 if eq[-1] > 0 else -100.0
        peaks = np.maximum.accumulate(eq)
        mdds[b] = float(np.min(eq / peaks - 1.0) * 100.0)
        sharpes[b] = compute_annualized_sharpe(sample, rf_annual=rf_annual)

    return {
        "cagr_ci95": [round(float(np.percentile(cagrs, 2.5)), 2), round(float(np.percentile(cagrs, 97.5)), 2)],
        "sharpe_ci95": [round(float(np.percentile(sharpes, 2.5)), 2), round(float(np.percentile(sharpes, 97.5)), 2)],
        "mdd_ci95": [round(float(np.percentile(mdds, 2.5)), 2), round(float(np.percentile(mdds, 97.5)), 2)],
    }


def sanitize_corporate_action_splits(
    panels: dict[str, pd.DataFrame],
    jump_threshold: float = 0.22,
) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """修復 Yahoo Finance 未回溯調整之停牌面額分拆／減資斷層。

    僅校正還原價序列（Close / Open / High / Low），保留 RawClose / RawOpen 供實務零股股數取整。
    額外防護：偵測「前日零成交量且隔日開盤跳空 > jump_threshold」及「單日還原收盤斷層 > 45%（超過台股 ±10% 漲跌停 4 倍以上之異常分拆）」事件。
    """
    out = {k: df.copy() for k, df in panels.items()}
    c = out["Close"].to_numpy(dtype=float)
    o = out["Open"].to_numpy(dtype=float)
    has_hl = "High" in out and "Low" in out
    h = out["High"].to_numpy(dtype=float) if has_hl else None
    l = out["Low"].to_numpy(dtype=float) if has_hl else None
    v = out["Volume"].to_numpy(dtype=float)
    cols = list(out["Close"].columns)
    dates = out["Close"].index
    fixed_events: list[dict] = []

    n_rows, n_cols = c.shape
    for j in range(n_cols):
        for t in range(2, n_rows):
            prev_c = c[t - 1, j]
            cur_o = o[t, j]
            cur_c = c[t, j]
            if not (np.isfinite(prev_c) and prev_c > 0):
                continue

            prev_zero_vol = (not np.isfinite(v[t - 1, j])) or (v[t - 1, j] == 0.0)
            ratio = None
            if prev_zero_vol and np.isfinite(cur_o) and cur_o > 0 and abs(cur_o / prev_c - 1.0) > jump_threshold:
                ratio = float(cur_o / prev_c)
            elif np.isfinite(cur_o) and cur_o > 0 and abs(cur_o / prev_c - 1.0) > 0.45:
                # 台股個股單日漲跌幅為 ±10%，非興櫃股開盤出現 >45% 斷層必為未調整之分割／減資
                ratio = float(cur_o / prev_c)
            elif (not np.isfinite(cur_o)) and np.isfinite(cur_c) and cur_c > 0 and abs(cur_c / prev_c - 1.0) > 0.45:
                ratio = float(cur_c / prev_c)

            if ratio is not None and 0.02 <= ratio <= 25.0:
                c[:t, j] *= ratio
                o[:t, j] *= ratio
                if has_hl and h is not None and l is not None:
                    h[:t, j] *= ratio
                    l[:t, j] *= ratio
                fixed_events.append({
                    "ticker": cols[j],
                    "date": dates[t].strftime("%Y-%m-%d"),
                    "adj_factor": round(ratio, 4),
                })

    out["Close"] = pd.DataFrame(c, index=dates, columns=cols)
    out["Open"] = pd.DataFrame(o, index=dates, columns=cols)
    if has_hl and h is not None and l is not None:
        out["High"] = pd.DataFrame(h, index=dates, columns=cols)
        out["Low"] = pd.DataFrame(l, index=dates, columns=cols)
    return out, fixed_events


@dataclass
class PurgedWalkForwardFold:
    fold_id: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def make_purged_walk_forward_folds(
    n_rows: int,
    start_idx: int,
    n_folds: int = 5,
    min_train_bars: int = 500,
    embargo_bars: int = 10,
) -> list[PurgedWalkForwardFold]:
    """產生 Anchored Purged Walk-Forward 切分（每折訓練期與未見測試期之間強制插入 embargo_bars 淨化帶）。"""
    usable = n_rows - start_idx - min_train_bars - embargo_bars
    if usable < n_folds * 40:
        raise ValueError("樣本數不足以建立指定折數之 Purged Walk-Forward 切分。")
    test_len = usable // n_folds
    folds: list[PurgedWalkForwardFold] = []
    for k in range(n_folds):
        train_start = start_idx
        train_end = start_idx + min_train_bars + k * test_len
        test_start = train_end + embargo_bars
        test_end = n_rows if k == n_folds - 1 else min(n_rows, test_start + test_len)
        if test_end - test_start >= 30:
            folds.append(PurgedWalkForwardFold(k + 1, train_start, train_end, test_start, test_end))
    return folds
