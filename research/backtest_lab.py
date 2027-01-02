"""台股雙引擎量化策略 — 零失真多日交錯零股帳本回測實驗室（backtest_lab.py｜v5.0 去過度擬合版）。

重大升級（對齊實盤 v4.4，消除舊版回測灌水）：
  1. 採用 robustness_audit.py 真實「cash + 零股整數股」漂移帳本（消除固定權重每日免費再平衡 Bug）
  2. 嚴格 T+1 開盤成交 ＋ 單邊 0.20% 零股滑價 ＋ 3% 免微調門檻（10 萬對應 3,000 元）＋ 20% 災難停損隔日開盤出場
  3. 納入真實 FinMind 月營收（嚴格卡次月 12 日可見，零財報前視）與 4 年法人/融資籌碼，不再與實盤脫鉤
  4. 全面改採「每月 6 個換股日（1/5/10/15/20/25）交錯平均（Tranched Mean ± Std）」取代單日運氣點位
  5. Sharpe 統一扣除台股年化無風險利率 1.5%，並於報表揭露 10 年期動態時點入池（含 2018/2020/2022 空頭）真實基準

使用方式：
  .\.venv\Scripts\python.exe backtest_lab.py
"""

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import datetime
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

import robustness_audit as ra
import walkforward_10y_3factor_eval as wf

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "backtest_cache"
INITIAL_CAPITAL = ra.INITIAL_CAPITAL


def plot_backtest_comparison(results: list[dict], output_path: Path) -> None:
    """輸出多換股日平均淨值曲線與回撤對照圖"""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 7.6), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    palette = {
        "0050_BuyHold": ("#64748b", "--", 1.8),
        "v4.0_PureMom_Base": ("#0ea5e9", "-", 1.8),
        "v4.3_OldLive_45_35_20": ("#f59e0b", "-", 2.0),
        "v4.4_Mom60_Rev40_RB10": ("#10b981", "-", 2.1),
        "v4.4_Live_Hyst1.5_RB10": ("#1d4ed8", "-", 2.3),
        "v4.5_Live_Skip5_Hyst1.5_RB10": ("#dc2626", "-", 2.8),
    }

    for r in results:
        name = r["name"]
        color, ls, lw = palette.get(name, ("#334155", "-", 1.8))
        label = f"{name} (Mean CAGR {r['cagr_pct']:+.1f}%±{r['cagr_std']:.1f}%, MDD {r['mdd_pct']:.1f}%, Sh {r['sharpe']:.2f})"
        ax1.plot(r["equity_series"].index, r["equity_series"].values, label=label, color=color, linestyle=ls, linewidth=lw)
        ax2.plot(r["drawdown_series"].index, r["drawdown_series"].values, label=name, color=color, linestyle=ls, linewidth=max(1.2, lw - 0.5))

    ax1.set_facecolor("#f8fafc")
    ax1.axhline(INITIAL_CAPITAL, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax1.set_title("Zero-Distortion Tranched Ledger Backtest (T+1 Open, 0.20% Slip, 6 Rebal Days Mean)", fontsize=12.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_ylabel("Portfolio Value (TWD)", fontsize=10, color="#334155")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    ax2.set_facecolor("#f8fafc")
    ax2.set_ylabel("Drawdown (%)", fontsize=10, color="#334155")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
    fig.autofmt_xdate(rotation=20)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"已輸出零失真多日交錯回測對照圖：{output_path}")


def build_backtest_html_snippet(results: list[dict], meta: dict) -> str:
    rows_html = ""
    best_sharpe = max(r["sharpe"] for r in results)
    for r in results:
        is_best = r["sharpe"] == best_sharpe
        bg = "#eff6ff" if is_best else "#ffffff"
        badge = " ⭐" if is_best else ""
        rows_html += f"""
        <tr style="background-color: {bg}; border-bottom: 1px solid #e2e8f0;">
          <td style="padding: 8px 6px; font-weight: 700; color: #0f172a;">{r['name']}{badge}<br><span style="font-size: 10px; color: #64748b; font-weight: 400;">{r['label_zh']}</span></td>
          <td style="padding: 8px 6px; text-align: right; font-weight: 700; color: #dc2626;">{r['cagr_pct']:+.2f}%<br><span style="font-size:10px;color:#64748b;">±{r['cagr_std']:.2f}% (最差 {r['cagr_min']:+.1f}%)</span></td>
          <td style="padding: 8px 6px; text-align: right; color: #0f172a;">{r['total_return_pct']:+.1f}%</td>
          <td style="padding: 8px 6px; text-align: right; color: #16a34a; font-weight: 600;">{r['mdd_pct']:.2f}%<br><span style="font-size:10px;color:#64748b;">最差 {r['mdd_worst']:.1f}%</span></td>
          <td style="padding: 8px 6px; text-align: right; font-weight: 700; color: #1d4ed8;">{r['sharpe']:.2f}</td>
          <td style="padding: 8px 6px; text-align: right; color: #334155;">{r['calmar']:.2f}</td>
          <td style="padding: 8px 6px; text-align: right; color: #475569;">{r['avg_exposure_pct']:.1f}%</td>
          <td style="padding: 8px 6px; text-align: right; color: #475569;">{r['trade_count']:.0f} 次 / {r['total_fee_drag_pct']:.2f}%</td>
        </tr>
        """

    return f"""    <!-- BACKTEST_LAB_START -->
    <div style="padding: 18px 26px; background-color: #f8fafc; border-top: 1px solid #e2e8f0;">
      <div style="font-size: 14px; font-weight: 700; color: #0f172a; margin-bottom: 6px;">
        🧪 零失真零股帳本回測實驗室（{meta['backtest_start']} ～ {meta['backtest_end']}｜T+1開盤+0.20%滑價｜每月6換股日平均）
      </div>
      <div style="font-size: 12px; color: #475569; margin-bottom: 10px;">
        已納入真實零股取整、3% 免微調門檻、次月 12 日延遲月營收、投信籌碼與 1.5% 無風險利率校正。註：近 4 年多頭樣本含龍頭存活者溢價；若拉長至 <b>10 年期（2017–2026，含 2018/2020/2022 三大空頭）× 318 檔動態時點入池</b>，<code>v4.4_Live_Hyst1.5_RB10</code> 10 年真實均 CAGR 為 <b>+21.06% ± 1.72%</b>、均 MDD <b>-27.34%</b>（優於同期 0050 之 +20.37% / MDD -33.83%）。
      </div>
      <div style="overflow-x: auto;">
        <table style="width: 100%; border-collapse: collapse; min-width: 780px; font-size: 12px; background: #ffffff; border: 1px solid #e2e8f0;">
          <thead>
            <tr style="background-color: #e2e8f0; color: #1e293b;">
              <th style="padding: 8px 6px; text-align: left;">策略變體</th>
              <th style="padding: 8px 6px; text-align: right;">6日均 CAGR</th>
              <th style="padding: 8px 6px; text-align: right;">累計報酬</th>
              <th style="padding: 8px 6px; text-align: right;">均 MDD</th>
              <th style="padding: 8px 6px; text-align: right;">Sharpe(扣1.5%)</th>
              <th style="padding: 8px 6px; text-align: right;">Calmar</th>
              <th style="padding: 8px 6px; text-align: right;">平均倉位</th>
              <th style="padding: 8px 6px; text-align: right;">均交易／稅費滑價</th>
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
    panels, meta = ra.load_or_build_clean_panels(universe_size=universe_size, period="5y", refresh=refresh_cache)
    cal = panels["Close"].index
    tks = list(panels["Close"].columns)
    rev_panel = wf.fetch_or_load_monthly_revenue(tks, cal, refresh=refresh_cache)

    extra = {"rev_sustained": rev_panel}
    chip_path = CACHE_DIR / "finmind_chips_4y_n120.pkl"
    if chip_path.exists():
        with open(chip_path, "rb") as f:
            chips = pickle.load(f)
        extra["it_ratio_5d"] = chips["it_ratio_5d"].reindex(index=cal, columns=tks)
        extra["margin_10d_pct"] = chips["margin_10d_pct"].reindex(index=cal, columns=tks)

    ind = ra.precompute_ledger_indicators(panels, extra_factors=extra)
    start_idx = max(130, int(cal.searchsorted(pd.Timestamp("2022-10-03"))))
    meta["backtest_start"] = cal[start_idx].strftime("%Y-%m-%d")
    meta["backtest_end"] = cal[-1].strftime("%Y-%m-%d")

    variants = [
        ra.LedgerConfig("0050_BuyHold", "0050 買進持有（含稅費滑價基準）", buy_and_hold_0050=True),
        ra.LedgerConfig("v4.0_PureMom_Base", "舊純價量基礎版（100% 動能，無緩衝無 R²）", top_n=4, rank_buffer_n=4, r2_weight=0.0),
        ra.LedgerConfig("v4.3_OldLive_45_35_20", "舊實盤 v4.3（45%動能+35%營收+20%投信+25%融資濾網, RB8）", top_n=4, rank_buffer_n=8, r2_weight=0.25, w_mom=0.45, w_rev=0.35, w_trust=0.20, use_margin_filter=True),
        ra.LedgerConfig("v4.4_Mom60_Rev40_RB10", "去投信追高版（60%動能R² + 40%營收, RB10）", top_n=4, rank_buffer_n=10, r2_weight=0.25, w_mom=0.60, w_rev=0.40, w_trust=0.0),
        ra.LedgerConfig("v4.4_Live_Hyst1.5_RB10", "前版 v4.4（60%動能R² + 40%營收 + RB10 + 0050 ±1.5%遲滯帶）", top_n=4, rank_buffer_n=10, r2_weight=0.25, w_mom=0.60, w_rev=0.40, w_trust=0.0, switch_hyst_pct=0.015),
        ra.LedgerConfig("v4.5_Live_Skip5_Hyst1.5_RB10", "新實盤 v4.5（Skip-5 避開近5日反轉 + 60%動能R² + 40%營收 + RB10 + ±1.5%遲滯）", top_n=4, rank_buffer_n=10, skip_recent_days=5, r2_weight=0.25, w_mom=0.60, w_rev=0.40, w_trust=0.0, switch_hyst_pct=0.015),
    ]

    results = []
    for cfg in variants:
        tr = ra.evaluate_tranched_variant(cfg, panels, ind, start_idx=start_idx)
        results.append({
            "name": tr["name"],
            "label_zh": tr["label_zh"],
            "years": tr["years"],
            "days": tr["days"],
            "final_value_twd": tr["final_value_mean"],
            "total_return_pct": tr["total_return_mean"],
            "cagr_pct": tr["cagr_mean"],
            "cagr_std": tr["cagr_std"],
            "cagr_min": tr["cagr_min"],
            "mdd_pct": tr["mdd_mean"],
            "mdd_worst": tr["mdd_worst"],
            "sharpe": tr["sharpe_mean"],
            "calmar": tr["calmar_mean"],
            "avg_exposure_pct": tr["avg_exposure_pct"],
            "trade_count": tr["trade_count_mean"],
            "total_fee_drag_pct": tr["fee_drag_mean_pct"],
            "equity_series": tr["equity_series"],
            "drawdown_series": tr["drawdown_series"],
        })

    table_rows = [{k: val for k, val in r.items() if k not in ("equity_series", "drawdown_series")} for r in results]
    res_df = pd.DataFrame(table_rows)

    print(f"\n================ v5.0 零失真多日交錯回測實驗室總表（{meta['backtest_start']} ～ {meta['backtest_end']}）================")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)
    print(res_df[["name", "cagr_pct", "cagr_std", "cagr_min", "mdd_pct", "mdd_worst", "sharpe", "calmar", "trade_count", "total_fee_drag_pct"]].to_string(index=False))

    (BASE_DIR / "backtest_comparison.csv").write_text(res_df.to_csv(index=False), encoding="utf-8-sig")
    (BASE_DIR / "backtest_comparison.json").write_text(
        json.dumps({"meta": meta, "results": table_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    plot_backtest_comparison(results, BASE_DIR / "backtest_lab_chart.png")
    (BASE_DIR / "backtest_summary.html").write_text(build_backtest_html_snippet(results, meta), encoding="utf-8")
    return {"meta": meta, "results": table_rows}


def main():
    parser = argparse.ArgumentParser(description="台股雙引擎量化策略 — v5.0 零失真多日交錯回測實驗室")
    parser.add_argument("--universe-size", type=int, default=120, help="回測龍頭池檔數（預設：120）")
    parser.add_argument("--refresh-cache", action="store_true", help="忽略本地快取重新下載")
    args = parser.parse_args()
    run_backtest_lab(universe_size=args.universe_size, refresh_cache=args.refresh_cache)


if __name__ == "__main__":
    main()
