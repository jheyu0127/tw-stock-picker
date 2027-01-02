# Research & Backtest Scripts (`research/`)

本目錄存放一次性或離線執行的量化回測、參數消融、Walk-Forward 與 CPCV/PBO/DSR 驗證腳本，與根目錄的正式排程程式（`free_tw_all_picker.py`、`short_term_scanner.py`、`short_term_exit_monitor.py`、`etf_tracker.py`、`track_performance.py`、`live_vs_backtest_report.py`）分離管理。

## 執行方式

請於專案根目錄執行（各腳本皆已透過 `research/_bootstrap.py` 自動將專案根目錄與 `research/` 加入 `sys.path`）：

```bash
python research/model_validation_v5.py
python research/model_upgrade_eval_v5.py
python research/model_final_ablation_v5.py
python research/backtest_lab.py
```

> [!IMPORTANT]
> 依據 [`docs/OOS_VALIDATION_PROTOCOL.md`](../docs/OOS_VALIDATION_PROTOCOL.md)，2017–2026 年為已使用過之開發與交叉驗證樣本；**2027-01-01 起之實盤期間為嚴格鎖定之樣本外驗證期（Untouched Holdout）**，不得將 2027+ 資料回灌至本目錄腳本重新調參。
