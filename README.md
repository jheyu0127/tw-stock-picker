# 台股雙引擎量化選股與風控系統（tw-stock-picker-main）

一套完全使用**免費官方與公開資料源**（TWSE、TPEx、FinMind、Yahoo Finance、TDCC 集保、Google News RSS）建構的台股零股量化系統，包含**長線雙引擎（v4.5 Skip-5 去過度擬合版）**、**1～10 日短線波段雷達與盤後出場監控（v4.0 風險調整品質動能＋放寬停損利版）**、**2027 官方交易日曆**、**防重複抽樣 AFML 驗證模組（CPCV / PBO / DSR）**，以及**免打字離線 Web / Desktop / Android App**。

---

## 1. 系統核心模組架構

| 類別 | 檔案 | 功能說明 |
| :--- | :--- | :--- |
| **核心共用與統計驗證** | `core/config.py`、`core/validation.py` | 統一 `.env`、台股升降檔位、民國日期轉換，以及 AFML 組合淨化交叉驗證（CPCV）、回測過度擬合機率（PBO）、平減夏普比率（DSR）、非重疊事件去重與分割斷層清理 |
| **官方交易日曆 (2026–2027)** | `tw_calendar.py`、`tw_trading_days_2027.csv`、`tw_trading_days_2027.json` | 逐筆核對 TWSE 官方 API（2026 年 243 交易日、2027 年 242 交易日），支援 `TW_CALENDAR_STRICT=1` 嚴格模式與一鍵匯出年度交易日表 |
| **長線雙引擎 (v4.5)** | `free_tw_all_picker.py` | 50% `0050` 遲滯擇時（`±1.5%`）＋ 50% 龍頭 **Skip-5** 品質動能（60% 含 25% R²）＋ 持續月營收（40%），前 10 名續抱緩衝 |
| **長線績效對帳** | `track_performance.py` | 依 `history/picks_*.csv` 還原逐期真實對帳，輸出 `performance_chart.png` 與 `performance_summary.csv` |
| **短線波段雷達 (v4.0)** | `short_term_scanner.py` | 盤前 07:45 掃描：淘汰 10 年負期望追價（B/C/K），升級為 **W2 強勢五日淺回檔 ➔ M2 風險調整 Skip-5 品質動能**（相對 0050 強勢 RS60>0、低波動品質調整），整合隔夜防接刀、當沖／借券／相對外資賣壓防雷、資金總額上限正規化與 Top-10 續榜緩衝 |
| **短線盤後出場監控 (v4.0)** | `short_term_exit_monitor.py` | 盤後 14:30 檢核 `short_term_holdings.csv`：**收盤硬停損放寬至 `-10%`**、取消 `+8%` 硬頂改採**參考停利 `+16%` ＋ 漲逾 `+12%` 啟動／高點回撤 `6%` 收盤價移動停利**、**滿 10 交易日 Top-10 續榜展期**、**0050 破季線 -1.5% 防禦出場**，以及去重疊＋T+1 開盤＋滑價之歷史訊號誠實對帳 |
| **自選 ETF 追蹤** | `etf_tracker.py` | 專屬追蹤 `00406A`、`00919`、`0050` 之 MA20/60/120 位階、ETF 專屬 0.1% 稅率損益與 30 日除息預告 |
| **AI 質化研究員** | `ai_stock_agent.py` | 選用模組：整合近 14 日新聞與官方注意／處置公告嵌入 `report.html` |
| **信件寄送器** | `send_report_email.py` | Gmail SMTP (SSL 465 / STARTTLS 587) 寄出 HTML 報表與附件，支援 `--to` 指定收件人 |
| **10 年嚴格實證驗證** | `model_validation_v5.py`、`model_upgrade_eval_v5.py`、`model_final_ablation_v5.py`、`backtest_lab.py`、`robustness_audit.py` | 10 年（2017–2026）寬母體 PIT 動態入池、嚴格 T+1 開盤進出、0.20% 單邊滑價、CPCV/PBO/DSR 與 Anchored Purged Walk-Forward 檢定 |
| **自動化單元測試** | `tests/` + `.github/workflows/ci_tests.yml` | 每次 push / PR 自動驗證 2026–2027 交易日曆、防重疊統計邏輯、v4.0 出場監控與 Web App 資料轉換 |

---

## 2. 雲端排程時間表（台北時間 UTC+8）

| 排程時間 | Workflow | 執行內容 |
| :--- | :--- | :--- |
| **週一～週五 07:45** | `short_term_radar.yml` | 交易日檢核（`TW_CALENDAR_STRICT=1`）➔ `etf_tracker.py` ➔ `short_term_exit_monitor.py` ➔ `short_term_scanner.py` (v4.0) ➔ 歸檔並更新 Web App ➔ 寄送早報 |
| **週一～週五 14:30** | `short_term_exit_monitor.yml` | 交易日檢核（`TW_CALENDAR_STRICT=1`）➔ `short_term_exit_monitor.py` (v4.0) ➔ 寄送盤後出場警報或每日持股損益 |
| **每週日 19:30** | `weekly_picker.yml` | `free_tw_all_picker.py` (v4.5) ➔ `track_performance.py` ➔ 歸檔並更新 Web App ➔ 寄送長線週報 |
| **每次 Push / PR** | `ci_tests.yml` | 自動執行 2027 交易日曆檢核與 `python -m unittest discover -s tests -v` |

---

## 3. 10 年期去重複／零前視實證基準（2017-07 ～ 2026-12｜239 檔寬母體 PIT 動態池）

> 所有數據均嚴格採用：**Point-in-Time 動態流動性入池**、**嚴格 T+1 開盤進場與出場**、**法定全額手續費＋0.30% 證交稅＋單邊 0.20% 零股滑價（來回 ~0.985%）**、**零股整數取整**、**Sharpe 扣除 1.5% 無風險利率**，並修復 Yahoo 分割斷層與剔除重疊訊號膨脹。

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
# 執行全部單元測試與 2027 交易日曆檢查
python tw_calendar.py --check
python -m unittest discover -s tests -v

# 匯出 2027 完整交易日曆
python tw_calendar.py --export-year 2027

# 長線 v4.5 / 短線 v4.0 / 盤後監控 v4.0
python free_tw_all_picker.py
python short_term_scanner.py
python short_term_exit_monitor.py

# 個人持股修改後一鍵驗證並推送
.\sync_holdings.ps1
```
