"""實盤 vs 回測預期偏差分析引擎（core/drift.py）。

每月自動對照：
  1. `history/` 與 `long_term_trades_log.csv`（及可選 `performance_summary.json`） vs 長線 v4.5 10 年基準
  2. `history_short/` 與 `short_term_trades_log.csv`（及可選 `short_term_perf_summary.json`） vs 短線 v4.0 10 年基準
  3. `core.oos_protocol.audit_live_strategy_freeze()` 2027+ 鎖定參數指紋檢核

支援純離線計算與 HTML / Markdown / JSON 三格式報表產出。
"""
from __future__ import annotations

import glob
import html
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.config import now_tw
from core.logging_utils import get_logger
from core.oos_protocol import (
    LONG_TERM_V45_BASELINE,
    SHORT_TERM_V40_BASELINE,
    UNTOUCHED_OOS_START,
    audit_live_strategy_freeze,
)

logger = get_logger("core.drift")


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype={"代號": str})
    except Exception as exc:  # noqa: BLE001
        logger.warning("讀取 %s 失敗：%s", path, exc)
        return pd.DataFrame()


def _safe_read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("讀取 %s 失敗：%s", path, exc)
        return {}


def _list_snapshot_dates(folder: Path, prefix: str) -> list[str]:
    if not folder.exists():
        return []
    dates: list[str] = []
    pattern = re.compile(rf"^{re.escape(prefix)}(\d{{4}}-\d{{2}}-\d{{2}})\.csv$")
    for f in sorted(glob.glob(str(folder / f"{prefix}*.csv"))):
        m = pattern.match(os.path.basename(f))
        if m:
            dates.append(m.group(1))
    return dates


def _compute_trade_stats(df: pd.DataFrame, ret_col: str, pnl_col: str, date_col: str = "出場日") -> dict[str, Any]:
    if df.empty or ret_col not in df.columns:
        return {
            "count": 0,
            "oos_count": 0,
            "win_rate_pct": None,
            "avg_return_pct": None,
            "median_return_pct": None,
            "profit_factor": None,
            "total_pnl_twd": 0,
            "worst_trade_pct": None,
            "best_trade_pct": None,
            "avg_hold_days": None,
        }

    rets = pd.to_numeric(df[ret_col], errors="coerce").dropna()
    pnls = pd.to_numeric(df[pnl_col], errors="coerce").dropna() if pnl_col in df.columns else pd.Series(dtype=float)
    holds = pd.to_numeric(df["持有交易日"], errors="coerce").dropna() if "持有交易日" in df.columns else pd.Series(dtype=float)

    oos_count = 0
    if date_col in df.columns:
        dates = df[date_col].astype(str).str.strip()
        oos_count = int((dates >= UNTOUCHED_OOS_START).sum())

    if rets.empty:
        return {
            "count": 0,
            "oos_count": oos_count,
            "win_rate_pct": None,
            "avg_return_pct": None,
            "median_return_pct": None,
            "profit_factor": None,
            "total_pnl_twd": int(round(float(pnls.sum()))) if not pnls.empty else 0,
            "worst_trade_pct": None,
            "best_trade_pct": None,
            "avg_hold_days": round(float(holds.mean()), 1) if not holds.empty else None,
        }

    pos_sum = float(rets[rets > 0].sum())
    neg_sum = float(abs(rets[rets < 0].sum()))
    pf: float | None = round(pos_sum / neg_sum, 2) if neg_sum > 1e-9 else (None if pos_sum <= 0 else 99.0)

    return {
        "count": int(len(rets)),
        "oos_count": oos_count,
        "win_rate_pct": round(float((rets > 0).mean() * 100.0), 1),
        "avg_return_pct": round(float(rets.mean()), 2),
        "median_return_pct": round(float(rets.median()), 2),
        "profit_factor": pf,
        "total_pnl_twd": int(round(float(pnls.sum()))) if not pnls.empty else 0,
        "worst_trade_pct": round(float(rets.min()), 2),
        "best_trade_pct": round(float(rets.max()), 2),
        "avg_hold_days": round(float(holds.mean()), 1) if not holds.empty else None,
    }


def _classify_short_term_drift(
    live_stats: dict[str, Any],
    signal_perf: dict[str, Any],
    baseline: dict[str, Any],
) -> tuple[str, str]:
    """判定短線實盤 vs 回測預期狀態：INSUFFICIENT_SAMPLE / ON_TRACK / WATCH / ALERT。"""
    min_n = int(baseline["min_oos_trades_for_eval"])
    # 優先看真實結清筆數，若真實筆數不足再輔助參考去重歷史訊號筆數
    n_live = int(live_stats.get("count") or 0)
    if n_live < min_n:
        sig_n = int(signal_perf.get("evaluated_trades") or 0)
        return (
            "INSUFFICIENT_SAMPLE",
            f"實盤結清樣本僅 {n_live} 筆（達標門檻 {min_n} 筆；歷史訊號追蹤 {sig_n} 筆），尚未具統計檢定力，嚴禁因少數樣本任意調參。",
        )

    avg_ret = float(live_stats["avg_return_pct"])
    pf = float(live_stats["profit_factor"]) if live_stats["profit_factor"] is not None else 0.0
    exp_ret = float(baseline["expectancy_per_trade_pct"])
    exp_pf = float(baseline["profit_factor"])

    if avg_ret < 0.0 or pf < 0.95:
        return (
            "ALERT",
            f"實盤單筆期望 {avg_ret:+.2f}%（基準 {exp_ret:+.2f}%）、PF {pf:.2f}（基準 {exp_pf:.2f}）顯著落後回測，建議檢核滑價、執行紀律與市場環境結構變化。",
        )
    if avg_ret < exp_ret * 0.40 or pf < 1.15:
        return (
            "WATCH",
            f"實盤單筆期望 {avg_ret:+.2f}%、PF {pf:.2f} 偏低於 10 年基準（{exp_ret:+.2f}% / PF {exp_pf:.2f}），持續追蹤並保留原參數累積更多 OOS 樣本。",
        )
    return (
        "ON_TRACK",
        f"實盤單筆期望 {avg_ret:+.2f}%、PF {pf:.2f} 落於 10 年基準合理區間內，維持既有紀律運作。",
    )


def _classify_long_term_drift(
    snap_dates: list[str],
    perf_summary: dict[str, Any],
    baseline: dict[str, Any],
) -> tuple[str, str]:
    """判定長線實盤 vs 回測預期狀態：INSUFFICIENT_SAMPLE / ON_TRACK / WATCH / ALERT。"""
    min_snaps = int(baseline["min_oos_snapshots_for_eval"])
    oos_snaps = [d for d in snap_dates if d >= UNTOUCHED_OOS_START]
    if len(oos_snaps) < min_snaps:
        return (
            "INSUFFICIENT_SAMPLE",
            f"2027+ 樣本外長線快照累計 {len(oos_snaps)} 期（全部 {len(snap_dates)} 期，檢定門檻 {min_snaps} 期），持續累積未碰觸實盤紀錄。",
        )

    mdd = perf_summary.get("strategy_mdd_pct")
    ret = perf_summary.get("strategy_total_return_pct")
    bench = perf_summary.get("benchmark_total_return_pct")
    if isinstance(mdd, (int, float)) and float(mdd) < float(baseline["mdd_pct"]):
        return (
            "ALERT",
            f"實盤最大回撤 {mdd:.2f}% 已超過 10 年回測最大回撤（{baseline['mdd_pct']:.2f}%），請立即檢核大盤擇時與個股風控。",
        )
    if isinstance(ret, (int, float)) and isinstance(bench, (int, float)) and (float(ret) - float(bench)) < -10.0:
        return (
            "WATCH",
            f"長線累計報酬 {ret:+.2f}% 落後 0050（{bench:+.2f}%）逾 10 個百分點，需持續追蹤衛星動能與營收因子表現。",
        )
    return (
        "ON_TRACK",
        f"長線 2027+ OOS 快照已累計 {len(oos_snaps)} 期，淨值與風險指標維持在回測預期範圍內。",
    )


def build_live_vs_backtest_report(
    base_dir: Path,
    *,
    report_month: str | None = None,
) -> dict[str, Any]:
    """彙整長短線實盤歷史與 10 年回測基準之偏差分析結構化資料。"""
    current_tw = now_tw()
    month_str = report_month or current_tw.strftime("%Y-%m")

    # 1. 長線實盤資料
    lt_snaps = _list_snapshot_dates(base_dir / "history", "picks_")
    lt_oos_snaps = [d for d in lt_snaps if d >= UNTOUCHED_OOS_START]
    lt_trades_df = _safe_read_csv(base_dir / "long_term_trades_log.csv")
    lt_trade_stats = _compute_trade_stats(lt_trades_df, "含息報酬率(%)", "含息淨損益(元)")
    lt_perf = _safe_read_json(base_dir / "performance_summary.json")
    lt_status, lt_note = _classify_long_term_drift(lt_snaps, lt_perf, LONG_TERM_V45_BASELINE)

    # 2. 短線實盤資料
    st_snaps = _list_snapshot_dates(base_dir / "history_short", "short_picks_")
    st_oos_snaps = [d for d in st_snaps if d >= UNTOUCHED_OOS_START]
    st_trades_df = _safe_read_csv(base_dir / "short_term_trades_log.csv")
    st_trade_stats = _compute_trade_stats(st_trades_df, "淨報酬率(%)", "已實現淨損益(元)")
    st_oos_df = st_trades_df[st_trades_df["出場日"].astype(str).str.strip() >= UNTOUCHED_OOS_START] if (not st_trades_df.empty and "出場日" in st_trades_df.columns) else pd.DataFrame()
    st_oos_trade_stats = _compute_trade_stats(st_oos_df, "淨報酬率(%)", "已實現淨損益(元)")
    st_sig_perf = _safe_read_json(base_dir / "short_term_perf_summary.json")
    st_status, st_note = _classify_short_term_drift(st_trade_stats, st_sig_perf, SHORT_TERM_V40_BASELINE)

    # 3. 2027+ 鎖定參數指紋檢核
    freeze_audit = audit_live_strategy_freeze()

    statuses = [lt_status, st_status]
    if not freeze_audit["all_frozen_intact"] or "ALERT" in statuses:
        overall_status = "ALERT"
    elif "WATCH" in statuses:
        overall_status = "WATCH"
    elif all(s == "INSUFFICIENT_SAMPLE" for s in statuses):
        overall_status = "INSUFFICIENT_SAMPLE"
    else:
        overall_status = "ON_TRACK"

    return {
        "report_month": month_str,
        "generated_at_tw": current_tw.strftime("%Y-%m-%d %H:%M:%S"),
        "oos_holdout_start": UNTOUCHED_OOS_START,
        "overall_status": overall_status,
        "freeze_audit": freeze_audit,
        "long_term": {
            "status": lt_status,
            "summary_note": lt_note,
            "baseline": LONG_TERM_V45_BASELINE,
            "snapshots_total": len(lt_snaps),
            "snapshots_oos_2027_plus": len(lt_oos_snaps),
            "first_snapshot": lt_snaps[0] if lt_snaps else None,
            "latest_snapshot": lt_snaps[-1] if lt_snaps else None,
            "realized_trades": lt_trade_stats,
            "tracked_performance": {
                "strategy_total_return_pct": lt_perf.get("strategy_total_return_pct"),
                "benchmark_total_return_pct": lt_perf.get("benchmark_total_return_pct"),
                "strategy_mdd_pct": lt_perf.get("strategy_mdd_pct"),
                "periods": lt_perf.get("periods"),
            },
        },
        "short_term": {
            "status": st_status,
            "summary_note": st_note,
            "baseline": SHORT_TERM_V40_BASELINE,
            "snapshots_total": len(st_snaps),
            "snapshots_oos_2027_plus": len(st_oos_snaps),
            "first_snapshot": st_snaps[0] if st_snaps else None,
            "latest_snapshot": st_snaps[-1] if st_snaps else None,
            "realized_trades_all": st_trade_stats,
            "realized_trades_oos_2027_plus": st_oos_trade_stats,
            "signal_tracker": {
                "snapshots": st_sig_perf.get("snapshots", len(st_snaps)),
                "evaluated_trades": st_sig_perf.get("evaluated_trades", 0),
                "win_rate_pct": st_sig_perf.get("win_rate_pct"),
                "avg_net_return_pct": st_sig_perf.get("avg_net_return_pct"),
            },
            "drift_vs_baseline": {
                "expectancy_diff_pct": (
                    round(float(st_trade_stats["avg_return_pct"]) - float(SHORT_TERM_V40_BASELINE["expectancy_per_trade_pct"]), 2)
                    if st_trade_stats["avg_return_pct"] is not None
                    else None
                ),
                "profit_factor_diff": (
                    round(float(st_trade_stats["profit_factor"]) - float(SHORT_TERM_V40_BASELINE["profit_factor"]), 2)
                    if st_trade_stats["profit_factor"] is not None
                    else None
                ),
            },
        },
    }


def _fmt_val(val: Any, suffix: str = "", signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "—"
    if isinstance(val, float):
        return f"{val:+.2f}{suffix}" if signed else f"{val:.2f}{suffix}"
    if isinstance(val, int):
        return f"{val:+,}{suffix}" if signed else f"{val:,}{suffix}"
    return f"{val}{suffix}"


def _status_badge(status: str) -> tuple[str, str, str]:
    mapping = {
        "ON_TRACK": ("🟢 符合回測預期", "#15803d", "#dcfce7"),
        "INSUFFICIENT_SAMPLE": ("🔵 樣本累積中（暫不調參）", "#1d4ed8", "#dbeafe"),
        "WATCH": ("🟡 輕度偏差（持續觀察）", "#b45309", "#fef3c7"),
        "ALERT": ("🔴 顯著偏差／參數異動警示", "#b91c1c", "#fee2e2"),
    }
    return mapping.get(status, ("⚪ 未知狀態", "#475569", "#f1f5f9"))


def render_drift_markdown(report: dict[str, Any]) -> str:
    """輸出月度實盤 vs 回測偏差報告 Markdown。"""
    lt = report["long_term"]
    st = report["short_term"]
    fa = report["freeze_audit"]
    overall_lbl, _, _ = _status_badge(report["overall_status"])
    lt_lbl, _, _ = _status_badge(lt["status"])
    st_lbl, _, _ = _status_badge(st["status"])

    freeze_txt = "✅ 完整鎖定（實盤參數與 2027+ OOS 核准規格 100% 一致）" if fa["all_frozen_intact"] else "⚠️ 偵測到參數異動（請確認是否為核准版本升級）"
    st_all = st["realized_trades_all"]
    st_oos = st["realized_trades_oos_2027_plus"]
    lt_tr = lt["realized_trades"]

    return f"""# 月度「實盤 vs 回測預期」偏差報告（{report['report_month']}）

- **產生時間**：{report['generated_at_tw']}（台北時間）
- **2027+ 未碰觸樣本外（OOS）起算日**：`{report['oos_holdout_start']}`
- **整體評估燈號**：{overall_lbl}
- **參數鎖定稽核**：{freeze_txt}
  - 長線 v4.5 指紋：`{fa['long_term']['live_fingerprint']}`（鎖定基準：`{fa['long_term']['frozen_fingerprint']}`）
  - 短線 v4.0 指紋：`{fa['short_term']['live_fingerprint']}`（鎖定基準：`{fa['short_term']['frozen_fingerprint']}`）

---

## 1. 長線雙引擎 v4.5（實盤 vs 10 年基準）

- **狀態**：{lt_lbl}
- **判讀**：{lt['summary_note']}

| 指標 | 10 年回測基準 (2017–2026) | 實盤累計（全期 / 2027+ OOS） |
| :--- | :---: | :---: |
| 選股快照期數 | 6 換股日交錯 10 年 | {lt['snapshots_total']} 期 / **{lt['snapshots_oos_2027_plus']} 期** |
| 實盤已實現交易筆數 | — | {lt_tr['count']} 筆（OOS {lt_tr['oos_count']} 筆） |
| 實盤已實現淨損益 | — | {_fmt_val(lt_tr['total_pnl_twd'], ' 元', signed=True)} |
| 年化報酬 / 累計報酬 | CAGR {lt['baseline']['cagr_pct']:+.2f}% | 累計 {_fmt_val(lt['tracked_performance'].get('strategy_total_return_pct'), '%', signed=True)} |
| 最大回撤 (MDD) | {lt['baseline']['mdd_pct']:.2f}% | {_fmt_val(lt['tracked_performance'].get('strategy_mdd_pct'), '%')} |
| Sharpe (DSR) | {lt['baseline']['sharpe']:.2f} ({lt['baseline']['dsr']:.2f}) | 待滿 6 個月實盤後計算 |

---

## 2. 短線波段 v4.0（實盤 vs 10 年基準）

- **狀態**：{st_lbl}
- **判讀**：{st['summary_note']}

| 指標 | 10 年回測基準 (2017–2026) | 實盤累計（全期） | 2027+ OOS 專屬 |
| :--- | :---: | :---: | :---: |
| 雷達快照日數 | 10 年 PIT 動態池 | {st['snapshots_total']} 日 | **{st['snapshots_oos_2027_plus']} 日** |
| 已結清交易筆數 | 10 年去重樣本 | {st_all['count']} 筆 | **{st_oos['count']} 筆** |
| 勝率 | ~{st['baseline']['expected_win_rate_pct']:.1f}% | {_fmt_val(st_all['win_rate_pct'], '%')} | {_fmt_val(st_oos['win_rate_pct'], '%')} |
| 單筆平均淨報酬（期望值） | {st['baseline']['expectancy_per_trade_pct']:+.2f}% | {_fmt_val(st_all['avg_return_pct'], '%', signed=True)} | {_fmt_val(st_oos['avg_return_pct'], '%', signed=True)} |
| 獲利因子 (Profit Factor) | {st['baseline']['profit_factor']:.2f} | {_fmt_val(st_all['profit_factor'])} | {_fmt_val(st_oos['profit_factor'])} |
| 平均持有交易日 | ≤ 10 日（含續榜） | {_fmt_val(st_all['avg_hold_days'], ' 日')} | {_fmt_val(st_oos['avg_hold_days'], ' 日')} |
| 已實現淨損益 | — | {_fmt_val(st_all['total_pnl_twd'], ' 元', signed=True)} | {_fmt_val(st_oos['total_pnl_twd'], ' 元', signed=True)} |

---

## 3. 防過度擬合治理提醒

1. 2027 年之後的實盤紀錄為**完全未碰觸之樣本外驗證期（Untouched Holdout）**，在短線未滿 {st['baseline']['min_oos_trades_for_eval']} 筆獨立結清交易、長線未滿 {lt['baseline']['min_oos_snapshots_for_eval']} 期快照前，不應依短期波動修改策略參數。
2. 每年 12 月前請執行 `python tw_calendar.py --fetch <明年西元年>` 更新台股官方休市表。
"""


def render_drift_html(report: dict[str, Any]) -> str:
    """輸出月度實盤 vs 回測偏差報告 HTML（適合 Gmail 閱讀）。"""
    overall_lbl, overall_fg, overall_bg = _status_badge(report["overall_status"])
    lt = report["long_term"]
    st = report["short_term"]
    fa = report["freeze_audit"]
    lt_lbl, lt_fg, lt_bg = _status_badge(lt["status"])
    st_lbl, st_fg, st_bg = _status_badge(st["status"])
    st_all = st["realized_trades_all"]
    st_oos = st["realized_trades_oos_2027_plus"]
    lt_tr = lt["realized_trades"]

    freeze_badge = (
        "<span style='color:#15803d;font-weight:700;'>✅ 參數鎖定完好</span>"
        if fa["all_frozen_intact"]
        else "<span style='color:#b91c1c;font-weight:700;'>⚠️ 偵測到參數變動</span>"
    )

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head><meta charset="UTF-8"><title>月度實盤 vs 回測預期偏差報告 {html.escape(report['report_month'])}</title></head>
<body style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans TC',sans-serif;background:#f1f5f9;padding:12px;margin:0;color:#0f172a;">
  <div style="max-width:680px;margin:0 auto;background:#ffffff;border-radius:12px;overflow:hidden;box-shadow:0 4px 12px rgba(15,23,42,0.08);">
    <div style="background:linear-gradient(135deg,#0f172a 0%,#334155 100%);color:#ffffff;padding:18px 22px;">
      <h2 style="margin:0 0 6px 0;font-size:19px;">📐 月度「實盤 vs 回測預期」偏差報告（{html.escape(report['report_month'])}）</h2>
      <div style="font-size:12px;color:#cbd5e1;">產生時間：{html.escape(report['generated_at_tw'])} ｜ 2027+ OOS 起算日：{html.escape(report['oos_holdout_start'])}</div>
    </div>

    <div style="padding:14px 20px;background:{overall_bg};border-bottom:2px solid {overall_fg};">
      <div style="font-size:14px;font-weight:700;color:{overall_fg};">整體健康燈號：{overall_lbl}</div>
      <div style="font-size:12px;color:#334155;margin-top:4px;">
        2027+ 參數鎖定稽核：{freeze_badge}（長線 <code>{fa['long_term']['live_fingerprint']}</code>｜短線 <code>{fa['short_term']['live_fingerprint']}</code>）
      </div>
    </div>

    <div style="padding:16px 20px;">
      <h3 style="margin:0 0 6px 0;font-size:15px;">1. 長線雙引擎 v4.5</h3>
      <div style="padding:8px 12px;background:{lt_bg};border-left:4px solid {lt_fg};border-radius:4px;font-size:12px;margin-bottom:10px;">
        <strong style="color:{lt_fg};">{lt_lbl}</strong>：{html.escape(lt['summary_note'])}
      </div>
      <table style="width:100%;border-collapse:collapse;font-size:12px;margin-bottom:18px;">
        <thead>
          <tr style="background:#e2e8f0;color:#1e293b;">
            <th style="padding:7px;text-align:left;">指標</th>
            <th style="padding:7px;text-align:right;">10 年基準</th>
            <th style="padding:7px;text-align:right;">實盤現況</th>
          </tr>
        </thead>
        <tbody>
          <tr style="border-bottom:1px solid #e2e8f0;"><td style="padding:7px;">快照期數（全期 / 2027+ OOS）</td><td style="padding:7px;text-align:right;">10 年交錯</td><td style="padding:7px;text-align:right;">{lt['snapshots_total']} 期 / <strong>{lt['snapshots_oos_2027_plus']} 期</strong></td></tr>
          <tr style="border-bottom:1px solid #e2e8f0;"><td style="padding:7px;">已實現交易 / 淨損益</td><td style="padding:7px;text-align:right;">CAGR {lt['baseline']['cagr_pct']:+.2f}%</td><td style="padding:7px;text-align:right;">{lt_tr['count']} 筆（{_fmt_val(lt_tr['total_pnl_twd'], ' 元', signed=True)}）</td></tr>
          <tr style="border-bottom:1px solid #e2e8f0;"><td style="padding:7px;">最大回撤 (MDD)</td><td style="padding:7px;text-align:right;">{lt['baseline']['mdd_pct']:.2f}%</td><td style="padding:7px;text-align:right;">{_fmt_val(lt['tracked_performance'].get('strategy_mdd_pct'), '%')}</td></tr>
        </tbody>
      </table>

      <h3 style="margin:0 0 6px 0;font-size:15px;">2. 短線波段 v4.0</h3>
      <div style="padding:8px 12px;background:{st_bg};border-left:4px solid {st_fg};border-radius:4px;font-size:12px;margin-bottom:10px;">
        <strong style="color:{st_fg};">{st_lbl}</strong>：{html.escape(st['summary_note'])}
      </div>
      <table style="width:100%;border-collapse:collapse;font-size:12px;">
        <thead>
          <tr style="background:#e2e8f0;color:#1e293b;">
            <th style="padding:7px;text-align:left;">指標</th>
            <th style="padding:7px;text-align:right;">10 年基準</th>
            <th style="padding:7px;text-align:right;">實盤全期</th>
            <th style="padding:7px;text-align:right;">2027+ OOS</th>
          </tr>
        </thead>
        <tbody>
          <tr style="border-bottom:1px solid #e2e8f0;"><td style="padding:7px;">雷達快照 / 結清筆數</td><td style="padding:7px;text-align:right;">PF {st['baseline']['profit_factor']:.2f}</td><td style="padding:7px;text-align:right;">{st['snapshots_total']} 日 / {st_all['count']} 筆</td><td style="padding:7px;text-align:right;"><strong>{st['snapshots_oos_2027_plus']} 日 / {st_oos['count']} 筆</strong></td></tr>
          <tr style="border-bottom:1px solid #e2e8f0;"><td style="padding:7px;">單筆期望值</td><td style="padding:7px;text-align:right;">{st['baseline']['expectancy_per_trade_pct']:+.2f}%</td><td style="padding:7px;text-align:right;">{_fmt_val(st_all['avg_return_pct'], '%', signed=True)}</td><td style="padding:7px;text-align:right;">{_fmt_val(st_oos['avg_return_pct'], '%', signed=True)}</td></tr>
          <tr style="border-bottom:1px solid #e2e8f0;"><td style="padding:7px;">勝率 / PF</td><td style="padding:7px;text-align:right;">~{st['baseline']['expected_win_rate_pct']:.0f}% / {st['baseline']['profit_factor']:.2f}</td><td style="padding:7px;text-align:right;">{_fmt_val(st_all['win_rate_pct'], '%')} / {_fmt_val(st_all['profit_factor'])}</td><td style="padding:7px;text-align:right;">{_fmt_val(st_oos['win_rate_pct'], '%')} / {_fmt_val(st_oos['profit_factor'])}</td></tr>
          <tr style="border-bottom:1px solid #e2e8f0;"><td style="padding:7px;">已實現淨損益</td><td style="padding:7px;text-align:right;">—</td><td style="padding:7px;text-align:right;">{_fmt_val(st_all['total_pnl_twd'], ' 元', signed=True)}</td><td style="padding:7px;text-align:right;">{_fmt_val(st_oos['total_pnl_twd'], ' 元', signed=True)}</td></tr>
        </tbody>
      </table>
    </div>

    <div style="padding:12px 20px;background:#f8fafc;border-top:1px solid #e2e8f0;font-size:11px;color:#475569;line-height:1.6;">
      <strong>防過度擬合紀律：</strong>2027-01-01 起為完全未碰觸之樣本外驗證期（Untouched Holdout）。在累積足夠獨立樣本前（短線 ≥ {st['baseline']['min_oos_trades_for_eval']} 筆、長線 ≥ {lt['baseline']['min_oos_snapshots_for_eval']} 期），請維持鎖定參數執行，避免 data-snooping。
    </div>
  </div>
</body>
</html>
"""
