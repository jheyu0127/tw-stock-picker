# 台股雙引擎量化選股與風控系統（tw-stock-picker-main）

一套完全使用**免費官方與公開資料源**（TWSE、TPEx、FinMind、Yahoo Finance、TDCC 集保、Google News RSS）建構的台股零股量化系統，包含**長線雙引擎（v4.4 去過度擬合版）**、**1～7 日短線波段雷達與盤後出場監控**、**自選 ETF 追蹤器**，以及**零失真零股帳本回測實驗室（v5.0）**。

---

## 1. 系統核心模組架構

| 類別 | 檔案 | 功能說明 |
| :--- | :--- | :--- |
| **長線雙引擎 (v4.4)** | `free_tw_all_picker.py` | 50% `0050` 遲滯擇時（`±1.5%`）＋ 50% 龍頭動能營收 Top 4（60% 品質動能含 25% R² ＋ 40% 持續月營收，前 10 名續抱緩衝），輸出 `report.html`、`tw_all_free_picks.csv`、`picks_summary.json` |
| **長線績效對帳** | `track_performance.py` | 依 `history/picks_*.csv` 還原逐期真實對帳，輸出 `performance_chart.png` 與 `performance_summary.csv` |
| **短線波段雷達 (v3.1)** | `short_term_scanner.py` | 盤前 07:30 掃描 1～7 日零股**兩段式防禦四象限滿編梯隊（B ➔ C ➔ K ➔ [防禦期 W 五日淺回檔] ➔ M 品質動能領頭羊，每日滿 4 檔率 99.8%）**：`0050` 站穩月季線且波動 `< 18%` 開滿倉（4 檔 × 2.5 萬），破月線或波動 `18%～25%` 自動降防禦半倉（4 檔 × 1.25 萬＋優先 W 補位，MDD 壓低至 `-20.1%`），整合隔夜防接刀、當沖／借券雙防雷、注意股限半倉、7 日高息除息警示、自動歸檔 `history_short/` 與個人持股總覽 |
| **短線盤後出場監控 (v3.1)** | `short_term_exit_monitor.py` | 盤後 14:35 檢核 `short_term_holdings.csv`：觸發 `-7%` 收盤硬停損、實證寬鬆保本線（曾漲逾 `+8%` 回落 `+2%` 內提醒）、**自動串接當日 Top 4 榜單判斷「滿 7 日續榜免摩擦展期」或到期結清**，並追蹤 `history_short/` 實盤前瞻勝率 |
| **自選 ETF 追蹤** | `etf_tracker.py` | 專屬追蹤 `00406A`、`00919`、`0050` 之 MA20/60/120 位階、ETF 專屬 0.1% 稅率損益與 30 日除息預告，輸出 `etf_tracker_report.html` |
| **AI 質化研究員** | `ai_stock_agent.py` | 選用模組：整合近 14 日新聞與官方注意／處置公告，以多空辯論框架將質化評析嵌入 `report.html` |
| **信件寄送器** | `send_report_email.py` | 透過 Gmail SMTP (SSL 465 / STARTTLS 587) 寄出 HTML 報表與對應附件（自動辨識長線／短線主旨與附檔） |
| **零失真回測與審計** | `backtest_lab.py`、`robustness_audit.py`、`walkforward_10y_3factor_eval.py`、`overnight_500_10y_eval.py`、`short_term_robustness_audit.py`、`short_term_4slot_research.py` | 真實 `cash + 零股整數股` 漂移帳本、`T+1 開盤 + 0.20% 滑價`、次月 12 日延遲月營收、6 個換股日交錯平均、500 檔 10 年動態時點入池與短線四象限滿編實證 |

---

## 2. 環境設定（`.env`）與快速執行

### 2.1 `.env` 設定（參考 `.env.example`）
```env
FINMIND_TOKEN=你的_FinMind_免費註冊_Token
MAIL_USERNAME=your_gmail@gmail.com
MAIL_PASSWORD=16碼_Gmail_應用程式密碼
MAIL_TO=收件信箱@gmail.com
GEMINI_API_KEY=（選填，僅 ai_stock_agent.py 需要）
```

### 2.2 常用執行指令（PowerShell）
```powershell
# 1. 長線雙引擎週報（v4.4）並寄信
.\.venv\Scripts\python.exe free_tw_all_picker.py
.\.venv\Scripts\python.exe send_report_email.py --report report.html

# 2. 更新自選 ETF 追蹤（00406A / 00919 / 0050）
.\.venv\Scripts\python.exe etf_tracker.py

# 3. 盤前短線雷達（自動內嵌最新個人持股總覽）並寄信
.\.venv\Scripts\python.exe short_term_scanner.py
.\.venv\Scripts\python.exe send_report_email.py --report short_term_report.html

# 4. 盤後短線出場監控（14:35）並寄信
.\.venv\Scripts\python.exe short_term_exit_monitor.py
.\.venv\Scripts\python.exe send_report_email.py --report short_term_exit_report.html --subject "【台股短期出場警報】"

# 5. 零失真多日交錯回測實驗室（v5.0）
.\.venv\Scripts\python.exe backtest_lab.py
```

---

## 3. 自動化排程建議（Windows 工作排程器或 Antigravity `/schedule`）

| 排程時間（台北時間） | 建議執行內容 | 用途 |
| :--- | :--- | :--- |
| **週一～週五 07:30** | `etf_tracker.py` ➔ `short_term_scanner.py` ➔ `send_report_email.py --report short_term_report.html` | 美股／台指夜盤收盤後，產出當日盤前短線訊號與個人持股總覽 |
| **週一～週五 14:35** | `short_term_exit_monitor.py` ➔ 有緊急警報時寄送 `short_term_exit_report.html` | 盤後立即檢核 `-7%` 收盤硬停損、保本線與滿 7 交易日到期 |
| **每週六 09:00**（換股週：每月 14～20 日） | `free_tw_all_picker.py` ➔ `track_performance.py` ➔ `send_report_email.py --report report.html` | 產出長線 `v4.4` 週報、再平衡清單與真實對帳曲線 |

---

## 4. 去過度擬合實證基準（誠實期望值備忘）

> 所有數據均基於 **零失真零股帳本**（`T+1 開盤成交`、單邊 `0.20%` 滑價、零股取整、`3%` 免微調門檻、`T+1` 停損出場、Sharpe 扣除 `1.5%` 無風險利率）。

### 4.1 長線雙引擎 `v4.4`：10 年期 × 500 檔母體動態時點 Top 120（`2017-07 ～ 2026-12`）
- **`0050` 純買進持有**：10 年 CAGR `+20.37%`｜MDD `-33.83%`｜2022 熊市區間 **`-31.3%`**｜2020 Q1 **`-19.5%`**
- **`v4.4` 實盤版（60% 動能R² + 40% 營收 + RB10 + `±1.5%` 遲滯帶）**：
  - 10 年 6 換股日均 CAGR **`+16.95% ± 1.73%`**（318 檔大型母體為 `+21.06% ± 1.72%`）
  - 2022 升息熊市區間僅 **`-10.1%`**（MDD `-11.3%`，大幅躲過主跌段）、2018 貿易戰震盪年 **`-21.4%`**（優於無遲滯帶 `-29.9%`）、10 年交易摩擦壓低至 `40.55%`（較 `v4.0` 省下 `16.46%`）。
  - **實務認知**：在單一多頭期回測容易出現 40%～50% 幻覺；經歷完整 10 年空頭洗禮並消除存活者偏差後，合理長期年化期望值應設定在 **`17% ～ 21%`**，核心價值在於**系統性大空頭（如 2020、2022）時能守住本金**。

### 4.2 短線 1～7 日零股波段 `v3.0`：Top 200 × 4 年四象限滿編實證（含當沖 `<45%` ＋ 借券 `<3%` ＋ `T+1` 停損）
- **四象限正期望梯隊獨立檢定（每日雷達 Top-4 實選｜IS `2022–2024` vs Pure OOS `2025–2026`）**：
  - **✅ Tier 1 訊號 B（帶量突破 20 日高）**：全期 `n=223`｜**PF `1.36`**（`+0.94%/筆`）｜IS `PF 1.51`、OOS `PF 1.10`
  - **✅ Tier 2 訊號 C（強勢回測 10 日線）**：全期 `n=576`｜**PF `1.54`**（`+1.29%/筆`）｜IS `PF 1.20`、OOS `PF 2.06`
  - **✅ Tier 3 訊號 K（多頭 RSI2<25 超跌轉紅）**：全期 `n=218`｜**PF `1.46`**（`+0.93%/筆`）｜IS `PF 1.17`、OOS `PF 1.80`
  - **✅ Tier 4 訊號 M（品質動能營收領頭羊）**：全期 `n=2,424`｜**PF `1.27`**（`+0.71%/筆`）｜IS `PF 1.02`、OOS `PF 1.61`｜**單獨滿 4 檔覆蓋率 `99.7%`**
  - **🛑 已淘汰舊訊號 T／D（投信連買／投信順勢）**：Top-4 全期 **PF `0.79`／`0.82`**（`-0.42%`／`-0.36%/筆`，IS 與 OOS 皆負期望）
- **4 檔滿編組合（4 × 2.5 萬 ＝ 10 萬元，相關係數 `≤ 0.70` 去重）**：
  - **舊版 `v1`（B+C+T+D 負期望湊數）**：滿 4 檔率 `98.2%`｜CAGR **`-9.38%`**｜MDD `-58.39%`｜全期 `PF 0.84`
  - **前版 `v2`（僅用 B+C）**：CAGR `+32.39%`｜全期 `PF 1.70`，但**每日滿 4 檔率僅 `8.4%`（日均僅 `1.25` 檔）**
  - **🏆 新版 `v3.1`（兩段式防禦半倉 ＋ 防禦期 W 五日淺回檔補位 ＋ 7 日續榜免換倉）**：**每日滿 4 檔率 `99.8%`**｜CAGR **`+27.18%`**｜**MDD 大幅壓低至 `-20.13%`**（較 `v3.0` `-35.83%` 少跌 `15.7%`）｜**Calmar 升至 `1.35`、Sharpe 升至 `1.39`、全期 PF 升至 `1.74`**（IS `PF 1.81`、OOS `PF 1.66`）。同時實證證實過緊的 `+5%→+1%` 保本線會洗掉大波段（年化掉 `-7.45%`），故盤後監控已調校為寬鬆 `+8%→+2%` 獲利保護提醒。

---

## 5. 個人持股維護檔案
- **長線持股**：編輯 `long_term_holdings.csv`
- **短線持股**：編輯 `short_term_holdings.csv`（買進成交後填入即可啟動每日盤後出場與保本監控）
- **一鍵同步上雲端**：修改上述任一持股 CSV 後，執行 `.\sync_holdings.ps1`，將自動驗證格式並推送至 GitHub 雲端排程
- **歷史快取**：皆安全存放於 `backtest_cache/`（重複執行回測時免重複下載，節省 API 額度）
