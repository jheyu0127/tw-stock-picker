# Reports (`reports/`)

本目錄集中存放研究實證報告與每月自動產生之「實盤 vs 回測預期」偏差分析報告：

- `model_validation_v5_report.json`：10 年期（2017–2026）CPCV / PBO / DSR 基準驗證結果
- `model_upgrade_eval_v5_report.json`：短線 v4.0 與長線 v4.5 升級實證報告
- `model_final_ablation_v5_report.json`：最終架構消融實驗報告
- `live_vs_backtest_YYYY-MM.{json,md,html}`：由 `live_vs_backtest_report.py` 每月自動產出之實盤與回測預期偏差報告
