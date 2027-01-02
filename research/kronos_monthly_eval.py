r"""Kronos-mini 金融 K 線基礎模型 — 月頻雙引擎（v4.3 TrendR2）4 年無前視實證回測（kronos_monthly_eval.py）。

驗證目標：
  嚴格沿用 backtest_lab.py 的 v4.3 月頻雙引擎規則（50% 0050 擇時 + 50% 衛星 Top 4、
  Rank Buffer Top 8、TrendR2 25%、20% 災難底線、真實 0.1425% 手續費與 0.3%/0.1% 證交稅），
  檢驗加入 Kronos-mini 未來 20 個交易日（約 1 個月）預測後，能否真正提升 CAGR、Sharpe 或降低 MDD。

零前視偏誤設計：
  - 於每個換股日／大盤開關變動日收盤，Kronos 僅能看到 [T - 119 .. T] 之還原 OHLCV。
  - 同時拆解「模型發布前（2022-12～2025-08）」與「純未來樣本外（2025-09～2026-12）」檢定。

使用方式：
  .\.venv\Scripts\python.exe -u kronos_monthly_eval.py
"""

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import backtest_lab as blab
import short_term_backtest as stb
from kronos_model import Kronos, KronosPredictor, KronosTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "backtest_cache"

TOKENIZER_ID = "NeoQuasar/Kronos-Tokenizer-2k"
MODEL_ID = "NeoQuasar/Kronos-mini"


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_eligible_ranked_df(day_idx: int, close_df: pd.DataFrame, ind: dict, sat_cols: list[str], r2_weight: float = 0.25) -> pd.DataFrame:
    """完全沿用 backtest_lab.py v4.3 (TrendR2 25%) 篩選與基礎排序"""
    c_row = close_df.iloc[day_idx]
    m20_row = ind["ma20"].iloc[day_idx]
    m60_row = ind["ma60"].iloc[day_idx]
    b60_row = ind["bias60"].iloc[day_idx]
    val_row = ind["avg_val_20"].iloc[day_idx]
    mom_row = ind["comp_mom"].iloc[day_idx]
    r2_row = ind["r2_60"].iloc[day_idx]

    elig = []
    for tk in sat_cols:
        px = c_row[tk]
        if not (np.isfinite(px) and 15.0 <= px <= 2000.0):
            continue
        v20 = val_row[tk]
        if not (np.isfinite(v20) and v20 >= blab.MIN_AVG_VAL_20):
            continue
        if not (np.isfinite(m20_row[tk]) and np.isfinite(m60_row[tk]) and px > m20_row[tk] and px > m60_row[tk]):
            continue
        b60 = b60_row[tk]
        if not (np.isfinite(b60) and b60 <= blab.MAX_BIAS_60):
            continue
        mv = mom_row[tk]
        if not (np.isfinite(mv)):
            continue
        r2v = r2_row[tk] if np.isfinite(r2_row[tk]) else 0.5
        elig.append((tk, float(mv), float(r2v)))

    if not elig:
        return pd.DataFrame(columns=["tk", "mom", "r2", "r_mom", "r_r2", "base_score"])

    df_e = pd.DataFrame(elig, columns=["tk", "mom", "r2"])
    df_e["r_mom"] = df_e["mom"].rank(pct=True)
    df_e["r_r2"] = df_e["r2"].rank(pct=True)
    df_e["base_score"] = (1.0 - r2_weight) * df_e["r_mom"] + r2_weight * df_e["r_r2"]
    return df_e.sort_values("base_score", ascending=False).reset_index(drop=True)


def collect_monthly_decision_events(
    panels: dict[str, pd.DataFrame],
    ind: dict,
    start_idx: int,
    top_k_cands: int = 14,
) -> tuple[list[int], dict[int, pd.DataFrame], list[tuple[int, str]]]:
    """蒐集所有月頻換股日與大盤開關變動日的前 top_k_cands 檔合格衛星候選股"""
    close_df = panels["Close"]
    dates = close_df.index
    sat_cols = [c for c in close_df.columns if c != "0050.TW"]
    monthly_rebal, weekly_check = blab.build_event_dates(dates, start_idx)

    decision_days: list[int] = []
    elig_cache: dict[int, pd.DataFrame] = {}
    unique_events: list[tuple[int, str]] = []
    prev_scale = None

    for idx in range(start_idx, len(dates)):
        is_m = idx in monthly_rebal
        is_w = idx in weekly_check
        if not (is_m or is_w):
            continue
        p0 = float(close_df.iloc[idx]["0050.TW"])
        m20_0 = float(ind["ma20"].iloc[idx]["0050.TW"])
        m60_0 = float(ind["ma60"].iloc[idx]["0050.TW"])
        m120_0 = float(ind["ma120"].iloc[idx]["0050.TW"])
        new_scale = blab.determine_regime_scale(p0, m20_0, m60_0, m120_0, prev_scale, 0.0)
        changed = (prev_scale is None) or (new_scale != prev_scale)
        prev_scale = new_scale
        if not is_m and not changed:
            continue
        if new_scale <= 0.0:
            continue

        decision_days.append(idx)
        df_e = get_eligible_ranked_df(idx, close_df, ind, sat_cols, r2_weight=0.25)
        elig_cache[idx] = df_e
        for tk in df_e.head(top_k_cands)["tk"]:
            unique_events.append((idx, tk))

    return decision_days, elig_cache, unique_events


def infer_kronos_monthly(
    events: list[tuple[int, str]],
    panels: dict[str, pd.DataFrame],
    lookback: int = 120,
    pred_len: int = 20,
    sample_count: int = 5,
    batch_size: int = 32,
) -> dict[tuple[int, str], dict]:
    """批次執行 Kronos-mini 未來 20 交易日（約 1 個月）無前視推論"""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")

    dates = panels["Close"].index
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"載入 Kronos-mini 至 {device}，準備推論 {len(events)} 筆月頻候選事件（lookback={lookback}, pred_len={pred_len}, samples={sample_count}）...")
    t_load = time.time()
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID)
    model = Kronos.from_pretrained(MODEL_ID)
    tokenizer.eval()
    model.eval()
    predictor = KronosPredictor(model, tokenizer, device=device, max_context=512)
    print(f"模型載入完成（{time.time() - t_load:.1f}s）。")

    valid_items = []
    for idx, tk in events:
        s_i = idx - lookback + 1
        if s_i < 0:
            continue
        o = panels["Open"][tk].iloc[s_i : idx + 1].values.astype(np.float64)
        h = panels["High"][tk].iloc[s_i : idx + 1].values.astype(np.float64)
        l = panels["Low"][tk].iloc[s_i : idx + 1].values.astype(np.float64)
        c = panels["Close"][tk].iloc[s_i : idx + 1].values.astype(np.float64)
        v = panels["Volume"][tk].iloc[s_i : idx + 1].values.astype(np.float64)
        if not (np.all(np.isfinite(c)) and np.all(c > 0) and np.all(np.isfinite(o)) and np.all(np.isfinite(h)) and np.all(np.isfinite(l))):
            continue
        v = np.where(np.isfinite(v) & (v >= 0), v, 0.0)
        df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v, "amount": c * v})
        x_ts = pd.Series(dates[s_i : idx + 1]).reset_index(drop=True)
        rem = len(dates) - 1 - idx
        if rem >= pred_len:
            y_ts = pd.Series(dates[idx + 1 : idx + 1 + pred_len]).reset_index(drop=True)
        else:
            tail = list(dates[idx + 1 :])
            last_dt = tail[-1] if tail else dates[idx]
            extra = pd.bdate_range(last_dt + pd.Timedelta(days=1), periods=pred_len - len(tail))
            y_ts = pd.Series(tail + list(extra)).reset_index(drop=True)
        valid_items.append((idx, tk, df, x_ts, y_ts, float(c[-1])))

    scores: dict[tuple[int, str], dict] = {}
    t0 = time.time()
    total = len(valid_items)
    for start in range(0, total, batch_size):
        chunk = valid_items[start : start + batch_size]
        set_seed(100 + start)
        pred_dfs = predictor.predict_batch(
            df_list=[x[2] for x in chunk],
            x_timestamp_list=[x[3] for x in chunk],
            y_timestamp_list=[x[4] for x in chunk],
            pred_len=pred_len,
            T=0.8,
            top_p=0.9,
            sample_count=sample_count,
            verbose=False,
        )
        for (idx, tk, _, _, _, last_c), p_df in zip(chunk, pred_dfs):
            c5 = float(p_df["close"].iloc[min(4, len(p_df) - 1)])
            c10 = float(p_df["close"].iloc[min(9, len(p_df) - 1)])
            c20 = float(p_df["close"].iloc[-1])
            scores[(idx, tk)] = {
                "pred_5d": round((c5 / last_c - 1.0) * 100.0, 3),
                "pred_10d": round((c10 / last_c - 1.0) * 100.0, 3),
                "pred_20d": round((c20 / last_c - 1.0) * 100.0, 3),
            }
        done = min(start + batch_size, total)
        elapsed = time.time() - t0
        speed = done / max(elapsed, 1e-6)
        eta = (total - done) / max(speed, 1e-6)
        print(f"  月頻推論進度：{done}/{total} ({done / total * 100:.1f}%)｜{speed:.1f} 筆/秒｜剩餘約 {eta:.0f}s")

    print(f"全數 {len(scores)} 筆月頻推論完成（耗時 {time.time() - t0:.1f}s）。")
    return scores


def evaluate_signal_ic(
    events: list[tuple[int, str]],
    scores: dict[tuple[int, str], dict],
    close_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """檢驗 Kronos 20 日預測與真實未來 20 日報酬之 Spearman IC、分組勝率與樣本外表現"""
    dates = close_df.index
    n_days = len(dates)
    rows = []
    for idx, tk in events:
        sc = scores.get((idx, tk))
        if sc is None or idx + 20 >= n_days:
            continue
        p0 = float(close_df[tk].iloc[idx])
        p20 = float(close_df[tk].iloc[idx + 20])
        if not (np.isfinite(p0) and p0 > 0 and np.isfinite(p20) and p20 > 0):
            continue
        rows.append(
            {
                "date": dates[idx].strftime("%Y-%m-%d"),
                "ticker": tk,
                "pred_5d": sc["pred_5d"],
                "pred_10d": sc["pred_10d"],
                "pred_20d": sc["pred_20d"],
                "actual_20d": round((p20 / p0 - 1.0) * 100.0, 3),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df, {}

    def calc_block(sub: pd.DataFrame) -> dict:
        if sub.empty:
            return {"n": 0}
        ic20 = float(sub["pred_20d"].rank().corr(sub["actual_20d"].rank()))
        ic10 = float(sub["pred_10d"].rank().corr(sub["actual_20d"].rank()))
        pos = sub[sub["pred_20d"] > 0]
        neg = sub[sub["pred_20d"] <= 0]
        med = float(sub["pred_20d"].median())
        top = sub[sub["pred_20d"] >= med]
        bot = sub[sub["pred_20d"] < med]
        t_val = 0.0
        if len(pos) > 5 and len(neg) > 5:
            se = np.sqrt(pos["actual_20d"].var(ddof=1) / len(pos) + neg["actual_20d"].var(ddof=1) / len(neg))
            if se > 1e-9:
                t_val = float((pos["actual_20d"].mean() - neg["actual_20d"].mean()) / se)
        return {
            "n": int(len(sub)),
            "spearman_ic_20d": round(ic20, 4),
            "spearman_ic_10d": round(ic10, 4),
            "welch_t_gt0_vs_le0": round(t_val, 3),
            "all_avg_20d": round(float(sub["actual_20d"].mean()), 2),
            "all_win_pct": round(float((sub["actual_20d"] > 0).mean() * 100.0), 1),
            "gt0_n": int(len(pos)),
            "gt0_avg_20d": round(float(pos["actual_20d"].mean()), 2) if len(pos) else 0.0,
            "gt0_win_pct": round(float((pos["actual_20d"] > 0).mean() * 100.0), 1) if len(pos) else 0.0,
            "le0_n": int(len(neg)),
            "le0_avg_20d": round(float(neg["actual_20d"].mean()), 2) if len(neg) else 0.0,
            "le0_win_pct": round(float((neg["actual_20d"] > 0).mean() * 100.0), 1) if len(neg) else 0.0,
            "top_half_avg_20d": round(float(top["actual_20d"].mean()), 2),
            "bot_half_avg_20d": round(float(bot["actual_20d"].mean()), 2),
        }

    summary = {
        "full_4y": calc_block(df),
        "pre_release_2022_202508": calc_block(df[df["date"] < "2025-09-01"]),
        "pure_oot_202509_202612": calc_block(df[df["date"] >= "2025-09-01"]),
    }
    return df, summary


def simulate_v43_with_kronos(
    name: str,
    label_zh: str,
    close_df: pd.DataFrame,
    ind: dict,
    elig_cache: dict[int, pd.DataFrame],
    scores: dict[tuple[int, str], dict],
    start_idx: int,
    kronos_weight: float = 0.0,
    min_pred_20d: float | None = None,
    buy_and_hold_0050: bool = False,
) -> dict:
    """完全沿用 backtest_lab.py v4.3 模擬月頻雙引擎（加入可選 Kronos 權重或否決門檻）"""
    dates = close_df.index
    n_days = len(dates)
    cfg = blab.VariantConfig(name=name, label_zh=label_zh, top_n=4, rank_buffer_n=8, r2_weight=0.25, buy_and_hold_0050=buy_and_hold_0050)

    if buy_and_hold_0050:
        s0 = close_df["0050.TW"].iloc[start_idx:]
        eq = (s0 / s0.iloc[0]) * blab.INITIAL_CAPITAL * (1.0 - blab.BUY_FEE)
        res = blab.compute_performance_metrics(cfg, eq, total_fee_drag=blab.BUY_FEE, trade_count=1, avg_exposure=100.0)
        return {k: v for k, v in res.items() if k not in ("equity_series", "drawdown_series")}

    monthly_rebal, weekly_check = blab.build_event_dates(dates, start_idx)
    ret_df = ind["ret"]
    ma20 = ind["ma20"]
    ma60 = ind["ma60"]
    ma120 = ind["ma120"]

    equity_vals = np.full(n_days - start_idx, np.nan, dtype=float)
    equity = blab.INITIAL_CAPITAL
    weights: dict[str, float] = {}
    entry_prices: dict[str, float] = {}
    prev_scale = None
    total_fee_drag = 0.0
    trade_count = 0
    exposure_sum = 0.0

    def pick_sats(day_idx: int, target_n: int, current_held: set[str]) -> list[str]:
        if target_n <= 0 or day_idx not in elig_cache:
            return []
        df_e = elig_cache[day_idx].copy()
        if df_e.empty:
            return []

        df_e["k20"] = [scores.get((day_idx, tk), {}).get("pred_20d", np.nan) for tk in df_e["tk"]]
        if min_pred_20d is not None:
            # 僅對有推論的前 14 名套用否決（其餘未推論的照原順序排在後面或略過）
            df_e = df_e[df_e["k20"].notna() & (df_e["k20"] >= min_pred_20d)].copy()
            if df_e.empty:
                return []

        if kronos_weight > 0.0:
            # 對有推論值的候選計算百分比排名，無推論值者給中性 0.5
            has_k = df_e["k20"].notna()
            df_e["r_k"] = 0.5
            if has_k.sum() >= 2:
                df_e.loc[has_k, "r_k"] = df_e.loc[has_k, "k20"].rank(pct=True)
            df_e["score"] = (1.0 - kronos_weight) * df_e["base_score"] + kronos_weight * df_e["r_k"]
        else:
            df_e["score"] = df_e["base_score"]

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
                    if np.isfinite(cv) and cv > blab.MAX_PAIR_CORR:
                        return True
            return False

        chosen: list[str] = []
        if current_held:
            for tk in df_e.head(8)["tk"]:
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
        if idx > start_idx and weights:
            day_ret = sum(w * float(ret_df.iloc[idx][tk]) for tk, w in weights.items() if np.isfinite(ret_df.iloc[idx][tk]))
            equity *= 1.0 + day_ret

        exposure_sum += sum(weights.values()) * 100.0
        equity_vals[idx - start_idx] = equity

        # 20% 災難底線
        for tk in list(weights.keys()):
            if tk == "0050.TW":
                continue
            ep = entry_prices.get(tk)
            px = close_df.iloc[idx][tk]
            if ep and np.isfinite(px) and px <= ep * (1.0 - blab.DISASTER_SL_PCT):
                w_out = weights.pop(tk, 0.0)
                entry_prices.pop(tk, None)
                cost = w_out * (blab.SELL_FEE + blab.STOCK_TAX)
                equity *= 1.0 - cost
                total_fee_drag += cost
                trade_count += 1

        is_m = idx in monthly_rebal
        is_w = idx in weekly_check
        if not (is_m or is_w):
            continue

        p0 = float(close_df.iloc[idx]["0050.TW"])
        m20_0 = float(ma20.iloc[idx]["0050.TW"])
        m60_0 = float(ma60.iloc[idx]["0050.TW"])
        m120_0 = float(ma120.iloc[idx]["0050.TW"])
        new_scale = blab.determine_regime_scale(p0, m20_0, m60_0, m120_0, prev_scale, 0.0)
        changed = (prev_scale is None) or (new_scale != prev_scale)
        if not is_m and not changed:
            continue

        target_sat_n = 4 if new_scale == 1.0 else (2 if new_scale == 0.5 else 0)
        new_weights: dict[str, float] = {}
        if new_scale > 0.0:
            new_weights["0050.TW"] = 0.50 * new_scale
            curr_sat_held = {tk for tk in weights if tk != "0050.TW"}
            chosen_sats = pick_sats(idx, target_sat_n, curr_sat_held)
            for tk in chosen_sats:
                new_weights[tk] = 0.50 / 4.0

        rebal_cost = 0.0
        for tk in set(weights.keys()) | set(new_weights.keys()):
            old_w = weights.get(tk, 0.0)
            new_w = new_weights.get(tk, 0.0)
            if abs(new_w - old_w) < 1e-6:
                continue
            trade_count += 1
            if new_w > old_w:
                rebal_cost += (new_w - old_w) * blab.BUY_FEE
            else:
                tax = blab.ETF_TAX if tk == "0050.TW" else blab.STOCK_TAX
                rebal_cost += (old_w - new_w) * (blab.SELL_FEE + tax)

        if rebal_cost > 0:
            equity *= 1.0 - rebal_cost
            total_fee_drag += rebal_cost

        for tk in new_weights:
            if tk not in weights and tk != "0050.TW":
                entry_prices[tk] = float(close_df.iloc[idx][tk])
        for tk in list(entry_prices.keys()):
            if tk not in new_weights:
                entry_prices.pop(tk, None)

        weights = new_weights
        prev_scale = new_scale

    eq_s = pd.Series(equity_vals, index=dates[start_idx:], name=name)
    res = blab.compute_performance_metrics(cfg, eq_s, total_fee_drag=total_fee_drag, trade_count=trade_count, avg_exposure=exposure_sum / max(1, len(eq_s)))
    return {k: v for k, v in res.items() if k not in ("equity_series", "drawdown_series")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Kronos-mini 月頻雙引擎 v4.3 4 年實證回測")
    parser.add_argument("--lookback", type=int, default=120)
    parser.add_argument("--pred-len", type=int, default=20)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=14)
    args = parser.parse_args()

    panels, meta = stb.load_or_fetch_ohlcv_5y(universe_size=120, refresh_cache=False)
    close_df = panels["Close"]
    val_df = (panels["Close"] * panels["Volume"]).fillna(0.0)
    ind = blab.precompute_indicators(close_df, val_df)

    start_idx = 250  # 2022-12-29 ～ 2026-12-23（完整近 4 年）
    dates = close_df.index
    print(f"月頻回測區間：{dates[start_idx].strftime('%Y-%m-%d')} ～ {dates[-1].strftime('%Y-%m-%d')}（共 {len(dates) - start_idx} 個交易日）")

    dec_days, elig_cache, events = collect_monthly_decision_events(panels, ind, start_idx=start_idx, top_k_cands=args.top_k)
    print(f"共 {len(dec_days)} 個月頻／開關決策日、{len(events)} 筆候選股推論事件。")

    cache_path = CACHE_DIR / f"kronos_monthly_mini_lb{args.lookback}_p{args.pred_len}_s{args.samples}_k{args.top_k}.json"
    if cache_path.exists():
        print(f"載入已快取月頻推論分數：{cache_path.name}")
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        scores = {(int(k.split("|")[0]), k.split("|")[1]): v for k, v in raw.items()}
    else:
        scores = infer_kronos_monthly(events, panels, lookback=args.lookback, pred_len=args.pred_len, sample_count=args.samples, batch_size=32)
        cache_path.write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in scores.items()}, ensure_ascii=False), encoding="utf-8")

    sig_df, ic_summary = evaluate_signal_ic(events, scores, close_df)
    print("\n================ 一、月頻（20日）訊號層級統計檢定 ================")
    for blk, title in [
        ("full_4y", "全 4 年 (2022-12～2026-12)"),
        ("pre_release_2022_202508", "發布前 (2022-12～2025-08)"),
        ("pure_oot_202509_202612", "純樣本外 (2025-09～2026-12)"),
    ]:
        b = ic_summary[blk]
        print(f"[{title}] n={b['n']} | IC(20D)={b['spearman_ic_20d']:+.4f} | IC(10D)={b['spearman_ic_10d']:+.4f} | Welch t={b['welch_t_gt0_vs_le0']:+.3f}")
        print(f"   All: Win {b['all_win_pct']}% Avg {b['all_avg_20d']:+.2f}% | >0%(n={b['gt0_n']}): Win {b['gt0_win_pct']}% Avg {b['gt0_avg_20d']:+.2f}% | <=0%(n={b['le0_n']}): Win {b['le0_win_pct']}% Avg {b['le0_avg_20d']:+.2f}%")
        print(f"   Top 50% Avg {b['top_half_avg_20d']:+.2f}% vs Bottom 50% Avg {b['bot_half_avg_20d']:+.2f}%")

    variants = [
        ("0050_BuyHold", "大盤基準｜0050 純買進持有", 0.0, None, True),
        ("v43_Baseline_NoKronos", "現行線上版｜v4.3 (RankBuffer8 + TrendR2 25%)", 0.0, None, False),
        ("v43_Kronos_W15", "實驗組 1｜v4.3 (85%) + Kronos 20D (15%)", 0.15, None, False),
        ("v43_Kronos_W25", "實驗組 2｜v4.3 (75%) + Kronos 20D (25%)", 0.25, None, False),
        ("v43_Kronos_VetoNeg5", "實驗組 3｜v4.3 排法 ＋ 剔除 Kronos 20D < -5%", 0.0, -5.0, False),
        ("v43_Kronos_VetoNeg0", "實驗組 4｜v4.3 排法 ＋ 僅買 Kronos 20D > 0%", 0.0, 0.0, False),
    ]
    rows = [
        simulate_v43_with_kronos(nm, lbl, close_df, ind, elig_cache, scores, start_idx=start_idx, kronos_weight=kw, min_pred_20d=mp, buy_and_hold_0050=bh)
        for nm, lbl, kw, mp, bh in variants
    ]
    res_df = pd.DataFrame(rows)
    print("\n================ 二、月頻雙引擎 v4.3 實戰組合對照總表（近 4 年含真實稅費）================")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 190)
    print(
        res_df[
            ["name", "total_return_pct", "cagr_pct", "mdd_pct", "sharpe", "calmar", "avg_exposure_pct", "trade_count"]
        ].to_string(index=False)
    )

    out_json = BASE_DIR / "kronos_eval_monthly_mini.json"
    out_json.write_text(json.dumps({"ic_summary": ic_summary, "portfolio": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已匯出月頻實證報告：{out_json.name}")


if __name__ == "__main__":
    main()
