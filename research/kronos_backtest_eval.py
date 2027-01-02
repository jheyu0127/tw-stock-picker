r"""Kronos 金融 K 線基礎模型 — 台股 1～7 天短線無前視偏誤實證回測腳本（kronos_backtest_eval.py）。

驗證目標（方案 A）：
  嚴格沿用 short_term_backtest.py 的 5 年還原 OHLCV 資料庫與真實台股零股摩擦成本
  （手續費 5.5 折 + 證交稅 0.3% + 零股來回滑價 0.3% ≈ 0.76%/筆），
  檢驗 Kronos（NeoQuasar/Kronos-small 或 Kronos-mini）作為「BC 短線候選股第二關 AI 驗證」
  是否能真正提升勝率、獲利因子（PF）、期望值與風險調整報酬。

零前視偏誤設計：
  - 於 T 日收盤產生候選訊號時，Kronos 僅能看到 [T - lookback + 1 .. T] 之還原 OHLCV 與成交金額，
    完全無法看到 T+1 之後任何價格資訊。
  - T+1 開盤進場（跳空逾 +4.5% 放棄），收盤跌破 -7% 硬停損，滿 7 個交易日時間停損。
  - 同時計算「全樣本訊號層級 IC（Spearman 相關係數）、正預測 vs 負預測分組勝率與 p 值」
    以及「實戰 3 倉組合層級（Baseline vs Kronos > 0% vs Kronos > +1% vs Kronos 排序）」。

使用方式：
  C:\Users\User\OneDrive\桌面\Kronos-master\.venv\Scripts\python.exe kronos_backtest_eval.py
"""

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kronos_model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402

import short_term_backtest as stb  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "backtest_cache"

MODEL_ZOO = {
    "mini": ("NeoQuasar/Kronos-Tokenizer-2k", "NeoQuasar/Kronos-mini", 2048),
    "small": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-small", 512),
    "base": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-base", 512),
}


def set_deterministic_seed(seed: int = 42) -> None:
    """固定隨機種子，確保每次驗證可重現"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_bc_signal_events(
    panels: dict[str, pd.DataFrame],
    ind: dict,
    start_idx: int,
    lookback: int,
) -> tuple[dict[int, list[tuple[str, str, float]]], list[tuple[int, str, str, float]]]:
    """預先蒐集所有 T 日收盤的 BC_Proven_Combined 候選訊號事件（零前視）"""
    n_days = len(panels["Close"].index)
    daily_map: dict[int, list[tuple[str, str, float]]] = {}
    unique_events: list[tuple[int, str, str, float]] = []

    for idx in range(max(start_idx, lookback), n_days - 1):
        sigs = stb.generate_daily_signals(idx, "BC_Proven_Combined", panels, ind)
        if sigs:
            daily_map[idx] = sigs
            for tk, stag, m60 in sigs:
                unique_events.append((idx, tk, stag, m60))

    return daily_map, unique_events


def build_event_input(
    panels: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
    idx: int,
    tk: str,
    lookback: int,
    pred_len: int,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, float] | None:
    """組合單一事件在 T 日收盤時點之嚴格過去 lookback 根還原 K 線"""
    start_i = idx - lookback + 1
    if start_i < 0:
        return None

    o = panels["Open"][tk].iloc[start_i : idx + 1].values.astype(np.float64)
    h = panels["High"][tk].iloc[start_i : idx + 1].values.astype(np.float64)
    l = panels["Low"][tk].iloc[start_i : idx + 1].values.astype(np.float64)
    c = panels["Close"][tk].iloc[start_i : idx + 1].values.astype(np.float64)
    v = panels["Volume"][tk].iloc[start_i : idx + 1].values.astype(np.float64)

    if not (np.all(np.isfinite(o)) and np.all(np.isfinite(h)) and np.all(np.isfinite(l)) and np.all(np.isfinite(c))):
        return None
    if c[-1] <= 0 or np.any(c <= 0):
        return None

    v = np.where(np.isfinite(v) & (v >= 0), v, 0.0)
    amt = c * v

    df = pd.DataFrame(
        {
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
            "amount": amt,
        }
    )
    x_ts = pd.Series(dates[start_i : idx + 1]).reset_index(drop=True)

    # 未來 pred_len 筆僅提供日期戳記（若靠近資料尾端則以營業日補齊時間戳，絕不洩漏價格）
    remain = len(dates) - 1 - idx
    if remain >= pred_len:
        y_ts = pd.Series(dates[idx + 1 : idx + 1 + pred_len]).reset_index(drop=True)
    else:
        tail_dates = list(dates[idx + 1 :])
        last_dt = tail_dates[-1] if tail_dates else dates[idx]
        extra = pd.bdate_range(last_dt + pd.Timedelta(days=1), periods=pred_len - len(tail_dates))
        y_ts = pd.Series(tail_dates + list(extra)).reset_index(drop=True)

    return df, x_ts, y_ts, float(c[-1])


def infer_kronos_scores(
    events: list[tuple[int, str, str, float]],
    panels: dict[str, pd.DataFrame],
    model_size: str = "small",
    lookback: int = 240,
    pred_len: int = 7,
    sample_count: int = 5,
    batch_size: int = 8,
    temperature: float = 0.8,
    top_p: float = 0.9,
) -> dict[tuple[int, str], dict]:
    """批次使用 Kronos 模型針對所有候選訊號事件推論未來 7 日漲跌幅與高點潛力"""
    dates = panels["Close"].index
    tok_id, mod_id, max_ctx = MODEL_ZOO[model_size]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"正在載入 Kronos-{model_size}（{mod_id}）至裝置：{device} ...")
    t_load = time.time()
    tokenizer = KronosTokenizer.from_pretrained(tok_id)
    model = Kronos.from_pretrained(mod_id)
    model.eval()
    tokenizer.eval()
    predictor = KronosPredictor(model, tokenizer, device=device, max_context=min(max_ctx, 512))
    print(f"模型載入完成（耗時 {time.time() - t_load:.1f} 秒）。開始批次推論 {len(events)} 筆歷史訊號...")

    valid_items = []
    for idx, tk, stag, m60 in events:
        built = build_event_input(panels, dates, idx, tk, lookback=lookback, pred_len=pred_len)
        if built is not None:
            valid_items.append((idx, tk, built))

    scores: dict[tuple[int, str], dict] = {}
    t0 = time.time()
    total = len(valid_items)

    for start in range(0, total, batch_size):
        chunk = valid_items[start : start + batch_size]
        df_list = [x[2][0] for x in chunk]
        x_ts_list = [x[2][1] for x in chunk]
        y_ts_list = [x[2][2] for x in chunk]
        last_closes = [x[2][3] for x in chunk]

        set_deterministic_seed(42 + start)
        pred_dfs = predictor.predict_batch(
            df_list=df_list,
            x_timestamp_list=x_ts_list,
            y_timestamp_list=y_ts_list,
            pred_len=pred_len,
            T=temperature,
            top_p=top_p,
            sample_count=sample_count,
            verbose=False,
        )

        for (idx, tk, _), last_c, p_df in zip(chunk, last_closes, pred_dfs):
            pred_end_c = float(p_df["close"].iloc[-1])
            pred_max_h = float(p_df["high"].max())
            pred_min_l = float(p_df["low"].min())
            scores[(idx, tk)] = {
                "pred_ret_7d": (pred_end_c / last_c - 1.0) * 100.0,
                "pred_max_up_7d": (pred_max_h / last_c - 1.0) * 100.0,
                "pred_max_dn_7d": (pred_min_l / last_c - 1.0) * 100.0,
            }

        done = min(start + batch_size, total)
        if done == total or (start // batch_size) % 10 == 0:
            elapsed = time.time() - t0
            speed = done / max(elapsed, 1e-6)
            eta = (total - done) / max(speed, 1e-6)
            print(f"  推論進度：{done}/{total} ({done / total * 100:.1f}%)｜速率 {speed:.1f} 筆/秒｜預估剩餘 {eta:.0f} 秒")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"全數 {len(scores)} 筆 Kronos 推論完成（總耗時 {time.time() - t0:.1f} 秒）。")
    return scores


def evaluate_signal_level(
    events: list[tuple[int, str, str, float]],
    scores: dict[tuple[int, str], dict],
    panels: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict]:
    """訊號層級無偏統計檢定：逐筆計算真實 7 天含稅費報酬，檢驗 Kronos 預測是否有真實區辨力"""
    dates = panels["Close"].index
    n_days = len(dates)
    rows = []

    for idx, tk, stag, m60 in events:
        sc = scores.get((idx, tk))
        if sc is None or idx + 1 >= n_days:
            continue

        open_px = float(panels["Open"][tk].iloc[idx + 1])
        prev_close = float(panels["Close"][tk].iloc[idx])
        if not (np.isfinite(open_px) and open_px > 0 and np.isfinite(prev_close) and prev_close > 0):
            continue
        # 沿用跳空 > +4.5% 放棄進場紀律
        if (open_px / prev_close - 1.0) > 0.045:
            continue

        buy_px = open_px * (1.0 + stb.SLIPPAGE_ONE_WAY)
        exit_idx = min(idx + stb.HOLD_DAYS, n_days - 1)
        exit_px = float(panels["Close"][tk].iloc[exit_idx])
        reason = f"滿{exit_idx - idx}日結算"

        for j in range(idx + 1, exit_idx + 1):
            cl = float(panels["Close"][tk].iloc[j])
            if np.isfinite(cl) and (cl / buy_px - 1.0) <= stb.CLOSE_STOP_LOSS:
                exit_idx = j
                exit_px = cl
                reason = "收盤-7%硬停損"
                break

        sell_px = exit_px * (1.0 - stb.SLIPPAGE_ONE_WAY)
        net_ret = ((sell_px / buy_px) * (1.0 - stb.SELL_FEE - stb.STOCK_TAX) / (1.0 + stb.BUY_FEE) - 1.0) * 100.0
        rows.append(
            {
                "signal_date": dates[idx].strftime("%Y-%m-%d"),
                "ticker": tk,
                "strategy": stag,
                "mom60_pct": round(m60 * 100.0, 2),
                "kronos_pred_7d_pct": round(sc["pred_ret_7d"], 3),
                "kronos_max_up_pct": round(sc["pred_max_up_7d"], 3),
                "kronos_max_dn_pct": round(sc["pred_max_dn_7d"], 3),
                "actual_net_ret_pct": round(net_ret, 3),
                "exit_reason": reason,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df, {}

    ic_spearman = float(df["kronos_pred_7d_pct"].rank().corr(df["actual_net_ret_pct"].rank()))
    ic_pearson = float(df["kronos_pred_7d_pct"].corr(df["actual_net_ret_pct"]))

    pos = df[df["kronos_pred_7d_pct"] > 0]
    neg = df[df["kronos_pred_7d_pct"] <= 0]
    strong_pos = df[df["kronos_pred_7d_pct"] >= 1.0]
    med = float(df["kronos_pred_7d_pct"].median())
    top_half = df[df["kronos_pred_7d_pct"] >= med]
    bot_half = df[df["kronos_pred_7d_pct"] < med]

    def grp_stat(sub: pd.DataFrame) -> dict:
        if sub.empty:
            return {"n": 0, "win_rate_pct": 0.0, "avg_net_ret_pct": 0.0, "pf": 0.0}
        r = sub["actual_net_ret_pct"].values
        w = r[r > 0]
        l = r[r <= 0]
        pf = float(w.sum() / abs(l.sum())) if (len(l) > 0 and abs(l.sum()) > 1e-6) else 0.0
        return {
            "n": int(len(sub)),
            "win_rate_pct": round(float((r > 0).mean() * 100.0), 1),
            "avg_net_ret_pct": round(float(r.mean()), 3),
            "pf": round(pf, 2),
        }

    # Welch t-stat（不需依賴 scipy）
    t_stat = 0.0
    if len(pos) > 5 and len(neg) > 5:
        v1 = pos["actual_net_ret_pct"].var(ddof=1)
        v2 = neg["actual_net_ret_pct"].var(ddof=1)
        se = np.sqrt(v1 / len(pos) + v2 / len(neg))
        if se > 1e-9:
            t_stat = float((pos["actual_net_ret_pct"].mean() - neg["actual_net_ret_pct"].mean()) / se)

    summary = {
        "total_eval_signals": int(len(df)),
        "spearman_ic": round(ic_spearman, 4),
        "pearson_ic": round(ic_pearson, 4),
        "welch_t_pos_vs_neg": round(t_stat, 3),
        "all_signals": grp_stat(df),
        "kronos_pred_gt_0": grp_stat(pos),
        "kronos_pred_le_0": grp_stat(neg),
        "kronos_pred_ge_1pct": grp_stat(strong_pos),
        "kronos_top_half": grp_stat(top_half),
        "kronos_bottom_half": grp_stat(bot_half),
    }
    return df, summary


def simulate_portfolio_variant(
    variant_name: str,
    label_zh: str,
    panels: dict[str, pd.DataFrame],
    daily_map: dict[int, list[tuple[str, str, float]]],
    scores: dict[tuple[int, str], dict],
    start_idx: int,
    min_pred_ret: float | None = None,
    rerank_by_kronos: bool = False,
) -> dict:
    """模擬與 short_term_backtest.py 完全一致的 3 倉實戰組合，對比加入 Kronos 二篩前後績效"""
    dates = panels["Close"].index
    n_days = len(dates)

    cash = stb.INITIAL_CAPITAL
    positions: dict[str, dict] = {}
    trades: list[stb.TradeRecord] = []
    equity_curve = np.full(n_days - start_idx, np.nan, dtype=float)
    pending_entries: list[tuple[str, str]] = []

    for idx in range(start_idx, n_days):
        dt = dates[idx]

        # 1) T+1 開盤進場
        for tk, stag in pending_entries:
            if len(positions) >= stb.MAX_CONCURRENT_POS or tk in positions:
                continue
            open_px = panels["Open"].iloc[idx][tk]
            prev_close = panels["Close"].iloc[idx - 1][tk]
            if not (np.isfinite(open_px) and open_px > 0 and np.isfinite(prev_close) and prev_close > 0):
                continue
            if (open_px / prev_close - 1.0) > 0.045:
                continue

            buy_px = float(open_px) * (1.0 + stb.SLIPPAGE_ONE_WAY)
            alloc = min(stb.POSITION_BUDGET, cash * 0.98)
            if alloc < 5000.0:
                continue
            fee = max(1.0, alloc * stb.BUY_FEE)
            shares = (alloc - fee) / buy_px
            cash -= alloc

            positions[tk] = {
                "strat": stag,
                "entry_idx": idx,
                "entry_date": dt,
                "entry_px": buy_px,
                "shares": shares,
                "cost_cash": alloc,
            }
        pending_entries = []

        # 2) 收盤停損／時間停損出場
        to_close: list[tuple[str, float, str]] = []
        for tk, pos in positions.items():
            hold_days = idx - pos["entry_idx"] + 1
            cl = float(panels["Close"].iloc[idx][tk])
            if not (np.isfinite(cl) and cl > 0):
                continue
            if (cl / pos["entry_px"] - 1.0) <= stb.CLOSE_STOP_LOSS:
                to_close.append((tk, cl, "收盤-7%硬停損"))
            elif hold_days >= stb.HOLD_DAYS or idx == n_days - 1:
                to_close.append((tk, cl, f"滿{stb.HOLD_DAYS}日結算"))

        for tk, raw_exit_px, reason in to_close:
            pos = positions.pop(tk)
            sell_px = raw_exit_px * (1.0 - stb.SLIPPAGE_ONE_WAY)
            gross_val = pos["shares"] * sell_px
            sell_fee = max(1.0, gross_val * stb.SELL_FEE)
            tax = gross_val * stb.STOCK_TAX
            net_proceeds = gross_val - sell_fee - tax
            cash += net_proceeds

            trades.append(
                stb.TradeRecord(
                    strategy=pos["strat"],
                    ticker=tk,
                    entry_date=pos["entry_date"],
                    exit_date=dt,
                    entry_px=pos["entry_px"],
                    exit_px=sell_px,
                    hold_days=idx - pos["entry_idx"] + 1,
                    gross_ret=(raw_exit_px / pos["entry_px"]) - 1.0,
                    net_ret=(net_proceeds / pos["cost_cash"]) - 1.0,
                    exit_reason=reason,
                )
            )

        pos_val = sum(
            pos["shares"] * float(panels["Close"].iloc[idx][tk])
            for tk, pos in positions.items()
            if np.isfinite(panels["Close"].iloc[idx][tk])
        )
        equity_curve[idx - start_idx] = cash + pos_val

        # 3) T 日收盤篩選明日進場標的
        free_slots = stb.MAX_CONCURRENT_POS - len(positions)
        if free_slots > 0 and idx < n_days - 1 and idx in daily_map:
            sigs = list(daily_map[idx])
            if min_pred_ret is not None:
                sigs = [
                    x for x in sigs
                    if (idx, x[0]) in scores and scores[(idx, x[0])]["pred_ret_7d"] >= min_pred_ret
                ]
            if rerank_by_kronos:
                sigs.sort(
                    key=lambda x: scores.get((idx, x[0]), {}).get("pred_ret_7d", -999.0),
                    reverse=True,
                )
            for tk, stag, _ in sigs:
                if tk not in positions and len(pending_entries) < free_slots:
                    pending_entries.append((tk, stag))

    eq_s = pd.Series(equity_curve, index=dates[start_idx:], name=variant_name)
    res = stb.summarize_short_backtest(variant_name, label_zh, eq_s, trades)
    return {k: v for k, v in res.items() if k not in ("equity_series", "drawdown_series")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Kronos 台股 1～7 天短線無前視實證回測")
    parser.add_argument("--model", choices=["mini", "small", "base"], default="small", help="Kronos 模型規格（預設：small）")
    parser.add_argument("--lookback", type=int, default=240, help="回看歷史 K 線根數（預設：240 日約 1 年）")
    parser.add_argument("--samples", type=int, default=5, help="蒙地卡羅平均路徑數（預設：5）")
    parser.add_argument("--batch-size", type=int, default=8, help="GPU 推論批次大小（預設：8，適配 GTX 1650 4GB）")
    args = parser.parse_args()

    panels, meta = stb.load_or_fetch_ohlcv_5y(universe_size=120, refresh_cache=False)
    ind = stb.precompute_short_indicators(panels)
    dates = panels["Close"].index
    start_idx = max(250, args.lookback)

    print(f"回測區間：{dates[start_idx].strftime('%Y-%m-%d')} ～ {dates[-1].strftime('%Y-%m-%d')}（共 {len(dates) - start_idx} 個交易日）")
    daily_map, events = collect_bc_signal_events(panels, ind, start_idx=start_idx, lookback=args.lookback)
    print(f"共蒐集到 {len(events)} 筆 BC 短線候選訊號事件（橫跨 {len(daily_map)} 個交易日）。")

    cache_score_path = CACHE_DIR / f"kronos_{args.model}_lb{args.lookback}_s{args.samples}_scores.json"
    if cache_score_path.exists():
        print(f"載入已快取的 Kronos 推論分數：{cache_score_path.name}")
        raw_cache = json.loads(cache_score_path.read_text(encoding="utf-8"))
        scores = {(int(k.split("|")[0]), k.split("|")[1]): v for k, v in raw_cache.items()}
    else:
        scores = infer_kronos_scores(
            events=events,
            panels=panels,
            model_size=args.model,
            lookback=args.lookback,
            pred_len=stb.HOLD_DAYS,
            sample_count=args.samples,
            batch_size=args.batch_size,
        )
        serializable = {f"{k[0]}|{k[1]}": v for k, v in scores.items()}
        cache_score_path.write_text(json.dumps(serializable, ensure_ascii=False), encoding="utf-8")

    # 1. 全樣本訊號層級統計檢定
    sig_df, sig_summary = evaluate_signal_level(events, scores, panels)
    print("\n================ 一、訊號層級無偏檢定（全樣本逐筆真實 7 日淨報酬）================")
    print(f"有效訊號總筆數：{sig_summary['total_eval_signals']} 筆")
    print(f"Spearman 等級相關係數 (IC)：{sig_summary['spearman_ic']:+.4f} ｜ Pearson 相關：{sig_summary['pearson_ic']:+.4f}")
    print(f"Kronos 看漲(>0%) vs 看跌(<=0%) Welch t 檢定值：t = {sig_summary['welch_t_pos_vs_neg']:+.3f}（|t| >= 1.96 為 95% 顯著）")
    for k, title in [
        ("all_signals", "全部 BC 訊號（對照基準）"),
        ("kronos_pred_gt_0", "Kronos 預測 > 0%（看漲通過）"),
        ("kronos_pred_le_0", "Kronos 預測 <= 0%（遭否決）"),
        ("kronos_pred_ge_1pct", "Kronos 預測 >= +1.0%（強看漲）"),
        ("kronos_top_half", "Kronos 預測前 50% 分位"),
        ("kronos_bottom_half", "Kronos 預測後 50% 分位"),
    ]:
        g = sig_summary[k]
        print(f"  - {title:24s}：n={g['n']:4d}｜勝率 {g['win_rate_pct']:5.1f}%｜單筆均淨報酬 {g['avg_net_ret_pct']:+.3f}%｜PF {g['pf']:.2f}")

    # 2. 實戰 3 倉組合層級 A/B 橫向對照
    variants = [
        ("Baseline_BC_NoKronos", "基準組｜現行 BC 短線聯軍（不用 Kronos）", None, False),
        ("BC_Kronos_Filter_GT0", "實驗組 1｜Kronos 預測 7 日 > 0% 才進場", 0.0, False),
        ("BC_Kronos_Filter_GT1", "實驗組 2｜Kronos 預測 7 日 >= +1% 才進場", 1.0, False),
        ("BC_Kronos_RerankOnly", "實驗組 3｜保留全部訊號，改以 Kronos 預測值優先排序", None, True),
        ("BC_Kronos_Filter0_Rerank", "實驗組 4｜Kronos > 0% 過濾 ＋ 依 Kronos 預測排序", 0.0, True),
    ]
    port_rows = [
        simulate_portfolio_variant(v_name, lbl, panels, daily_map, scores, start_idx=start_idx, min_pred_ret=mp, rerank_by_kronos=rr)
        for v_name, lbl, mp, rr in variants
    ]
    port_df = pd.DataFrame(port_rows)
    print("\n================ 二、3 倉實戰零股組合對照總表（含 0.76%/筆 完整稅費滑價）================")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 190)
    print(
        port_df[
            ["name", "trades", "win_rate_pct", "profit_factor", "expectancy_pct", "total_return_pct", "cagr_pct", "mdd_pct", "sharpe"]
        ].to_string(index=False)
    )

    out_json = BASE_DIR / f"kronos_eval_{args.model}.json"
    out_csv = BASE_DIR / f"kronos_eval_{args.model}_signals.csv"
    sig_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_json.write_text(
        json.dumps(
            {
                "config": {
                    "model": args.model,
                    "lookback": args.lookback,
                    "samples": args.samples,
                    "start_date": dates[start_idx].strftime("%Y-%m-%d"),
                    "end_date": dates[-1].strftime("%Y-%m-%d"),
                },
                "signal_level": sig_summary,
                "portfolio_level": port_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n已匯出實證結果：{out_json.name} 與 {out_csv.name}")


if __name__ == "__main__":
    main()
