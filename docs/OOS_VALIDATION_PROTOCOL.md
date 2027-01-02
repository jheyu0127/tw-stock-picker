# 2027+ 未碰觸樣本外驗證協議（Untouched Out-of-Sample Protocol）

## 1. 為何必須鎖定 2027+ 實盤樣本？

即使在 2017–2026 的 10 年期歷史資料上已完成 CPCV、PBO、DSR 與 Anchored Purged Walk-Forward 檢定，**在同一段 10 年資料上反覆歷經 v4.1 → v4.4 → v4.5 與 v3.0 → v3.1 → v4.0 調參，本身就會累積資料窺探（Data-Snooping）與多重檢定偏差**。

因此，本專案正式將資料切分為兩個互斥區間：

| 區間 | 時間範圍 | 用途與權限 |
| :--- | :--- | :--- |
| **開發與交叉驗證樣本（In-Sample / Research）** | `2017-07-01` ～ `2026-12-31` | 已用於因子設計、CPCV/DSR 與停損利結構消融；不得視為全新樣本外證明 |
| **鎖定實盤樣本外驗證期（Untouched Holdout OOS）** | **`2027-01-01` 起** | **嚴格禁止回灌至 `research/` 重新調參**，專供驗證長線 v4.5 與短線 v4.0 的真實樣本外期望值 |

---

## 2. 鎖定參數指紋（Frozen Strategy Fingerprints）

所有核准進入 2027+ OOS 驗證之核心參數皆登錄於 [`core/oos_protocol.py`](../core/oos_protocol.py)，並由 CI（`tests/test_oos_and_drift.py`）與每月偏差報告（`live_vs_backtest_report.py`）自動比對 SHA-256 指紋：

- **長線雙引擎 v4.5**：`CORE_RATIO=0.50`、`SAT_RATIO=0.50`、`TOP_N=4`、`RANK_BUFFER_HOLD_N=10`、`SKIP_RECENT_DAYS=5`、`TREND_R2_SUBWEIGHT=0.25`、`SWITCH_HYST_PCT=0.015`、`WEIGHTS={mom:0.60, rev:0.40, trust:0.00}`、`DISASTER_SL_PCT=0.20`
- **短線波段 v4.0**：`MAX_PICKS=4`、`ROLLOVER_RANK_N=10`、`CLOSE_SL_PCT=0.10`、`TP_REF_PCT=0.16`、`TRAIL_ARM_PCT=0.12`、`TRAIL_DROP_PCT=0.06`、`HOLD_TRADING_DAYS=10`、`MAX_SHORT_CORR=0.70`、`BEAR_0050_MA60_BUF=0.985`

---

## 3. 最小樣本數與再檢討門檻

為避免因短期雜訊而過早推翻策略或陷入追高殺低的過度調參：

1. **短線 v4.0**：至少累積 **15 筆以上** 2027+ 獨立結清交易（或 6 個月實盤）才進行統計顯著性檢討。
2. **長線 v4.5**：至少累積 **12 期以上** 2027+ 週報快照（至少 6 個月實盤）才評估超額報酬與回撤偏差。
3. **月度自動偏差追蹤**：每月 1 日 20:00（台北時間）由 `.github/workflows/monthly_drift_report.yml` 自動執行 `python live_vs_backtest_report.py`，將實盤績效對照 10 年回測基準輸出至 `reports/live_vs_backtest_YYYY-MM.{json,md,html}` 並寄送月報。
4. **交易日曆年度維護**：2027 年官方休市表（242 交易日）已完備；請於 **2027 年 12 月前** 執行 `python tw_calendar.py --fetch 2028` 補齊 2028 年休市表（12 月起現有排程預警信亦會自動提醒）。
