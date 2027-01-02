"""夜間任務 1：500 檔擴展母體 × 10 年期（2016–2026）動態時點入池去存活者偏差回測與圖表。

目的：
  將母體從 318 檔擴充至上市櫃前 500 大（80% 市值 ＋ 20% 成交額混合，納入大量衰退景氣股／中小型股），
  並於每個歷史換股日嚴格執行「當下近 60 日真實成交額前 120 大動態入池（Point-in-Time Top 120）」，
  使用零失真零股帳本引擎（T+1 開盤 + 0.20% 滑價 + 零股取整 + 3% 免微調 + T+1 停損 + 6 換股日平均 + 扣 1.5% 無風險利率），
  輸出：
    - overnight_10y_500_report.json
    - backtest_10y_500_chart.png

使用方式：
  .\.venv\Scripts\python.exe -u overnight_500_10y_eval.py
"""

import sys
from pathlib import Path as _BootstrapPath

for _p in (str(_BootstrapPath(__file__).resolve().parent.parent), str(_BootstrapPath(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import datetime
import json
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
OUT_JSON = BASE_DIR / "overnight_10y_500_report.json"
OUT_CHART = BASE_DIR / "backtest_10y_500_chart.png"


def plot_10y_chart(eq_map: dict[str, pd.Series], stats_map: dict[str, dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 7.6), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    palette = {
        "0050_BuyHold_10Y": ("#64748b", "--", 1.8),
        "PIT120_v40_Base": ("#0ea5e9", "-", 1.7),
        "PIT120_v43_PureMomR2": ("#f59e0b", "-", 1.9),
        "PIT120_v44_NoHyst": ("#10b981", "-", 2.0),
        "PIT120_v44_Live_Hyst1.5": ("#1d4ed8", "-", 2.7),
    }

    for name, eq in eq_map.items():
        st = stats_map[name]
        color, ls, lw = palette.get(name, ("#334155", "-", 1.8))
        dd = (eq / eq.cummax() - 1.0) * 100.0
        label = f"{name} (CAGR {st['cagr_mean']:+.1f}%±{st['cagr_std']:.1f}%, MDD {st['mdd_mean']:.1f}%, Sh {st['sharpe_mean']:.2f})"
        ax1.plot(eq.index, eq.values, label=label, color=color, linestyle=ls, linewidth=lw)
        ax2.plot(dd.index, dd.values, label=name, color=color, linestyle=ls, linewidth=max(1.2, lw - 0.5))

    ax1.set_facecolor("#f8fafc")
    ax1.axhline(ra.INITIAL_CAPITAL, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax1.set_yscale("log")
    ax1.set_title("10-Year Point-in-Time Dynamic Pool (500-Stock Universe -> PIT Top 120, 6-Day Tranched Ledger)", fontsize=12, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_ylabel("Portfolio Value (TWD, Log Scale)", fontsize=10, color="#334155")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.grid(True, which="both", linestyle="--", alpha=0.35, color="#cbd5e1")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    ax2.set_facecolor("#f8fafc")
    ax2.set_ylabel("Drawdown (%)", fontsize=10, color="#334155")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
    fig.autofmt_xdate(rotation=0)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"已輸出 500 檔 10 年期動態入池回測圖：{out_path}")


def main():
    panels, meta = ra.load_or_build_clean_panels(universe_size=500, period="10y", refresh=False)
    cal = panels["Close"].index
    tks = list(panels["Close"].columns)
    rev_panel = wf.fetch_or_load_monthly_revenue(tks, cal, refresh=False)
    ind = ra.precompute_ledger_indicators(panels, extra_factors={"rev_sustained": rev_panel})

    start_idx = 130
    bt_start = cal[start_idx].strftime("%Y-%m-%d")
    bt_end = cal[-1].strftime("%Y-%m-%d")

    models = [
        ra.LedgerConfig("0050_BuyHold_10Y", "0050 買進持有基準（10 年）", buy_and_hold_0050=True),
        ra.LedgerConfig("PIT120_v40_Base", "動態 Top120｜v4.0 純動能無緩衝", top_n=4, rank_buffer_n=4, r2_weight=0.0, dynamic_top_k=120),
        ra.LedgerConfig("PIT120_v43_PureMomR2", "動態 Top120｜v4.3 純動能 R² (RB8)", top_n=4, rank_buffer_n=8, r2_weight=0.25, dynamic_top_k=120),
        ra.LedgerConfig("PIT120_v44_NoHyst", "動態 Top120｜60%動能R² + 40%營收 (RB10)", top_n=4, rank_buffer_n=10, r2_weight=0.25, w_mom=0.60, w_rev=0.40, dynamic_top_k=120),
        ra.LedgerConfig("PIT120_v44_Live_Hyst1.5", "動態 Top120｜v4.4 實盤版（+0050 ±1.5%遲滯帶）", top_n=4, rank_buffer_n=10, r2_weight=0.25, w_mom=0.60, w_rev=0.40, switch_hyst_pct=0.015, dynamic_top_k=120),
    ]

    bear_regimes = [
        ("2018_貿易戰震盪空頭", "2018-01-23", "2019-01-04"),
        ("2020_Q1疫情熔斷崩盤", "2020-01-20", "2020-03-31"),
        ("2022_升息熊市全週期", "2022-01-03", "2022-10-25"),
    ]

    print(f"\n================ 夜間任務 1：500 檔母體 × 10 年期動態時點入池回測（{bt_start} ～ {bt_end}｜實載 {meta['universe_loaded']} 檔）================")
    results = []
    eq_map: dict[str, pd.Series] = {}
    stats_map: dict[str, dict] = {}

    for cfg in models:
        tr = ra.evaluate_tranched_variant(cfg, panels, ind, start_idx=start_idx)
        eq = tr["equity_series"]
        eq_map[cfg.name] = eq
        bears = {bname: wf.calc_subperiod_stats(eq, b0, b1) for bname, b0, b1 in bear_regimes}
        s_early = wf.calc_subperiod_stats(eq, bt_start, "2022-12-31")
        s_late = wf.calc_subperiod_stats(eq, "2023-01-01", bt_end)
        row = {
            "name": cfg.name,
            "label_zh": cfg.label_zh,
            "years": tr["years"],
            "cagr_mean": tr["cagr_mean"],
            "cagr_std": tr["cagr_std"],
            "cagr_min": tr["cagr_min"],
            "cagr_max": tr["cagr_max"],
            "total_return_mean": tr["total_return_mean"],
            "final_value_mean": tr["final_value_mean"],
            "mdd_mean": tr["mdd_mean"],
            "mdd_worst": tr["mdd_worst"],
            "sharpe_mean": tr["sharpe_mean"],
            "sharpe_min": tr["sharpe_min"],
            "calmar_mean": tr["calmar_mean"],
            "avg_exposure_pct": tr["avg_exposure_pct"],
            "trade_count_mean": tr["trade_count_mean"],
            "fee_drag_mean_pct": tr["fee_drag_mean_pct"],
            "period_2017_2022": s_early,
            "period_2023_2026": s_late,
            "bear_regimes": bears,
        }
        results.append(row)
        stats_map[cfg.name] = row
        print(
            f"  {cfg.name:<24} | 10Y均CAGR {row['cagr_mean']:5.2f}% ± {row['cagr_std']:4.2f}% (最差 {row['cagr_min']:5.2f}%) "
            f"| Sh {row['sharpe_mean']:.2f} | 均MDD {row['mdd_mean']:6.2f}% (最差 {row['mdd_worst']:6.2f}%) "
            f"| 摩擦 {row['fee_drag_mean_pct']:5.2f}%"
        )
        print(
            "    ↳ 空頭: " + " | ".join(
                f"{bn} {bs.get('ret_pct', 0):+5.1f}% (MDD {bs.get('mdd_pct', 0):5.1f}%)"
                for bn, bs in bears.items() if bs
            )
        )

    eq_df = pd.DataFrame(eq_map)
    yearly_table: dict[str, dict[str, float]] = {}
    print("\n  [500 檔母體 10 年逐年報酬 (%)]")
    for yr, g in eq_df.groupby(eq_df.index.year):
        yearly_table[str(yr)] = {}
        first_pos = eq_df.index.get_loc(g.index[0])
        line = f"    {yr}: "
        for col in eq_df.columns:
            base_v = float(eq_df[col].iloc[first_pos - 1]) if first_pos > 0 else float(g[col].iloc[0])
            r_yr = round((float(g[col].iloc[-1]) / base_v - 1.0) * 100.0, 2)
            yearly_table[str(yr)][col] = r_yr
            line += f"{col}={r_yr:+6.1f}%  "
        print(line)

    plot_10y_chart(eq_map, stats_map, OUT_CHART)

    payload = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "meta": meta,
        "backtest_range": f"{bt_start} ~ {bt_end}",
        "results": results,
        "yearly_returns": yearly_table,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n夜間任務 1 完成：{OUT_JSON.name} 與 {OUT_CHART.name}")


if __name__ == "__main__":
    main()
