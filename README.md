# 台股雙引擎量化選股與風控系統（tw-stock-picker-main）

一套完全使用**免費官方與公開資料源**（TWSE、TPEx、FinMind、Yahoo Finance、TDCC 集保、Google News RSS）建構的台股零股量化系統，包含**長線雙引擎（v4.5 Skip-5 去過度擬合版）**、**1～10 日短線波段雷達與盤後出場監控（v4.0 風險調整品質動能＋放寬停損利版）**、**2027 官方交易日曆**、**防重複抽樣 AFML 驗證模組（CPCV / PBO / DSR）**，以及**免打字離線 Web / Desktop / Android App**。

---

## 1. 系統核心模組架構

| 類別 | 檔案 | 功能說明 |
| :--- | :--- | :--- |
| **核心共用層（`core/`）** | `core/config.py`、`core/logging_utils.py`、`core/health.py`、`core/data.py`、`core/indicators.py`、`core/validation.py` | 統一 `.env`、台股升降檔位、統一日誌、資料源健康度與缺漏警示追蹤器（嵌入 HTML 報表橫幅）、集中化 HTTP/Yahoo/FinMind/TWSE/TPEx 重試與 TTL 快取、技術指標，以及 AFML 驗證工具（CPCV / PBO / DSR） |
| **長短線純邏輯與報表模組** | `core/long_term_factors.py`、`core/long_term_report.py`、`core/short_term_signals.py`、`core/short_term_report.py` | 將因子計算、遲滯狀態機、W2/M2 訊號、二次防雷、資金正規化與 HTML 報表渲染完全拆離為零網路純函式，支援固定假資料快照測試 |
| **2027+ OOS 鎖定與偏差月報** | `core/oos_protocol.py`、`core/drift.py`、`live_vs_backtest_report.py`、`docs/OOS_VALIDATION_PROTOCOL.md` | 明確區隔 2017–2026 開發期與 **2027-01-01 起未碰觸實盤樣本外驗證期**；以 SHA-256 指紋鎖定核准參數，每月自動產出「實盤 vs 回測預期」偏差報告至 `reports/` |
| **官方交易日曆 (2026–2027)** | `tw_calendar.py`、`tw_trading_days_2027.csv`、`tw_trading_days_2027.json` | 逐筆核對 TWSE 官方 API（2026 年 243 交易日、2027 年 242 交易日），支援 `TW_CALENDAR_STRICT=1` 嚴格模式與每年 12 月自動預警補齊隔年（2028）休市表 |
| **長線雙引擎 (v4.5)** | `free_tw_all_picker.py` | 50% `0050` 遲滯擇時（`±1.5%`）＋ 50% 龍頭 **Skip-5** 品質動能（60% 含 25% R²）＋ 持續月營收（40%），前 10 名續抱緩衝 |
| **長線績效對帳** | `track_performance.py` | 依 `history/picks_*.csv` 還原逐期真實對帳，輸出 `performance_chart.png` 與 `performance_summary.csv` |
| **短線波段雷達 (v4.0)** | `short_term_scanner.py` | 盤前 07:45 掃描：**W2 強勢五日淺回檔 ➔ M2 風險調整 Skip-5 品質動能**（相對 0050 強勢 RS60>0、低波動品質調整），整合隔夜防接刀、當沖／借券／相對外資賣壓防雷、資金總額上限正規化與 Top-10 續榜緩衝 |
| **短線盤後出場監控 (v4.0)** | `short_term_exit_monitor.py` | 盤後 14:30 檢核 `short_term_holdings.csv`：收盤硬停損 `-10%`、參考停利 `+16%` ＋ 漲逾 `+12%` 啟動／高點回撤 `6%` 移動停利、滿 10 交易日 Top-10 續榜展期、0050 破季線 `-1.5%` 防禦出場，以及去重疊＋T+1 開盤＋滑價歷史對帳 |
| **自選 ETF 追蹤** | `etf_tracker.py` | 專屬追蹤 `00406A`、`00919`、`0050` 之 MA20/60/120 位階、ETF 專屬 0.1% 稅率損益與 30 日除息預告 |
| **AI 質化研究員與寄信器** | `ai_stock_agent.py`、`send_report_email.py` | 整合近 14 日新聞與官方注意／處置公告嵌入 `report.html`，並透過 Gmail SMTP 寄送報表 |
| **離線研究腳本與實證報告** | `research/`、`reports/` | 集中管理 10 年（2017–2026）CPCV / PBO / DSR、消融實驗與 Walk-Forward 離線腳本與 JSON/MD 報告 |
| **品質把關與自動化測試** | `pyproject.toml`、`requirements.txt`（鎖版）、`requirements-dev.txt`、`tests/` + `.github/workflows/ci_tests.yml` | 精準鎖定套件版本；每次 push / PR 自動執行 `ruff` lint、`mypy` 型別檢查、2027 交易日曆檢核、2027+ 參數指紋稽核與 30 項單元／快照測試 |

---

## 2. 雲端排程時間表（台北時間 UTC+8）

| 排程時間 | Workflow | 執行內容 |
| :--- | :--- | :--- |
| **週一～週五 07:45** | `short_term_radar.yml` | 交易日檢核（`TW_CALENDAR_STRICT=1`）➔ `etf_tracker.py` ➔ `short_term_exit_monitor.py`（子步驟異常會寫入警示橫幅與信件標題，不再靜默吞錯）➔ `short_term_scanner.py` (v4.0) ➔ 歸檔並更新 Web App ➔ 寄送早報 |
| **週一～週五 14:30** | `short_term_exit_monitor.yml` | 交易日檢核（`TW_CALENDAR_STRICT=1`）➔ `short_term_exit_monitor.py` (v4.0) ➔ 寄送盤後出場警報或每日持股損益 |
| **每週日 19:30** | `weekly_picker.yml` | `free_tw_all_picker.py` (v4.5) ➔ `track_performance.py` ➔ 歸檔並更新 Web App ➔ 寄送長線週報 |
| **每月 1 日 20:00** | `monthly_drift_report.yml` | `live_vs_backtest_report.py` ➔ 歸檔 `reports/live_vs_backtest_YYYY-MM.{json,md}` ➔ 寄送月度「實盤 vs 回測預期」偏差報告 |
| **每次 Push / PR** | `ci_tests.yml` | 自動執行 `ruff check`、`mypy`、2027 交易日曆檢核、2027+ OOS 參數指紋稽核與 `python -m unittest discover -s tests -v` |

---

## 3. 10 年期去重複／零前視實證基準（2017-07 ～ 2026-12｜239 檔寬母體 PIT 動態池）

> 所有數據均嚴格採用：**Point-in-Time 動態流動性入池**、**嚴格 T+1 開盤進場與出場**、**法定全額手續費＋0.30% 證交稅＋單邊 0.20% 零股滑價（來回 ~0.985%）**、**零股整數取整**、**Sharpe 扣除 1.5% 無風險利率**，並修復 Yahoo 分割斷層與剔除重疊訊號膨脹。2027-01-01 起改列為獨立未碰觸樣本外驗證期（詳見 [`docs/OOS_VALIDATION_PROTOCOL.md`](docs/OOS_VALIDATION_PROTOCOL.md)）。

### 3.1 長線雙引擎 `v4.5`（PIT Top 120 × 6 換股日交錯平均）
| 策略版本 | 10 年 6 日均 CAGR | 均 MDD | Sharpe (DSR) | Calmar | 2020 熔斷 | 2022 熊市 | 2025–2026 OOS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0050` 純買進持有 | `+20.69% ± 0.00%` | `-33.83%` | `0.93` (0.99) | `0.61` | `-19.5%` | `-31.3%` | `+95.2%` |
| 前版 `v4.4`（無 Skip-5） | `+19.02% ± 3.20%` | `-33.37%` | `0.86` (0.99) | `0.58` | `-12.9%` | `-8.8%` | `+123.1%` |
| **🏆 新實盤 `v4.5`（加入 Skip-5）** | **`+21.34% ± 2.60%`** | **`-31.33%`** | **`0.95` (1.00)** | **`0.69`** | **`-13.0%`** | **`-1.6%`** | **`+136.4%`** |

### 3.2 短線波段 `v4.0`（PIT Top 150 × 4 檔零股實帳）
- **重疊訊號審計發現**：舊版每日重疊評估造成原型 M 高達 `76.3%`、W 達 `52.2%` 為重複抽樣；去重並拉長至 10 年後，舊追價原型 B/C/K 全數為負期望（PF `0.87～0.94`），僅 W/M 維持正期望。
- **放寬停損利與架構升級對照（10 年全期）**：
| 策略版本 | 10 年 CAGR | 10 年 MDD | Sharpe | PF | 單筆期望 | 95% Bootstrap CAGR CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 舊實盤（B+C+K+M｜SL -7% / 硬停利 +8% / 7日） | `-10.02%` | `-75.62%` | `-0.49` | `0.92` | `-0.29%` | `[-21.97%, +1.64%]` |
| 舊研究 v3.1（B+C+K+M｜SL -7% / 無TP / 7日） | `-0.21%` | `-58.73%` | `+0.03` | `1.03` | `+0.11%` | `[-14.61%, +14.67%]` |
| **🏆 新實盤 `v4.0`（W2+M2｜SL -10% / 移動+12%回撤6% / 10日 Top10續榜 / 0050破季線出場）** | **`+12.27%`** | **`-34.98%`** | **`+0.65`** | **`1.40`** | **`+1.26%`** | **`[+0.93%, +28.88%]`** |
| Anchored Purged Walk-Forward 5 折未見 OOS（2020–2026） | **`+12.61%`** | **`-24.85%`** | **`+0.65`** | — | — | — |

---

## 4. 常用執行指令（PowerShell）

```powershell
# 安裝鎖定版本相依套件（開發環境含 ruff / mypy）
pip install -r requirements-dev.txt

# 執行 Lint、型別檢查、2027 交易日曆檢查與全部單元／快照測試
ruff check core tests free_tw_all_picker.py short_term_scanner.py short_term_exit_monitor.py etf_tracker.py track_performance.py tw_calendar.py build_webapp_data.py ai_stock_agent.py send_report_email.py kronos_scorer.py live_vs_backtest_report.py
mypy core free_tw_all_picker.py short_term_scanner.py short_term_exit_monitor.py etf_tracker.py tw_calendar.py live_vs_backtest_report.py
python tw_calendar.py --check
python -m unittest discover -s tests -v

# 匯出 2027 完整交易日曆（2027 年 12 月前請執行 --fetch 2028 補齊明年休市表）
python tw_calendar.py --export-year 2027

# 長線 v4.5 / 短線 v4.0 / 盤後監控 v4.0 / 月度實盤 vs 回測偏差報告
python free_tw_all_picker.py
python short_term_scanner.py
python short_term_exit_monitor.py
python live_vs_backtest_report.py --strict-freeze

# 個人持股修改後一鍵驗證並推送
.\sync_holdings.ps1
```
