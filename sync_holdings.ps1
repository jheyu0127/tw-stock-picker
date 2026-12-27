<#
.SYNOPSIS
  一鍵驗證並同步個人長／短線持股 CSV 至 GitHub 雲端排程（sync_holdings.ps1）。
.DESCRIPTION
  每次買賣成交並修改 long_term_holdings.csv 或 short_term_holdings.csv 後執行本腳本：
    1. 自動執行 etf_tracker.py 與 short_term_exit_monitor.py 確認 CSV 格式與損益計算無誤
    2. 自動 git add / commit / pull --rebase / push 至 GitHub，確保隔日 07:30 與 14:35 雲端排程同步最新持股
#>

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Error "找不到虛擬環境 Python：$py"
    exit 1
}

Write-Host "1/3 正在驗證長線 ETF 與短線持股檔案..." -ForegroundColor Cyan
& $py -u etf_tracker.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $py -u short_term_exit_monitor.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n2/3 正在檢查持股異動並提交至 Git..." -ForegroundColor Cyan
git add long_term_holdings.csv short_term_holdings.csv
git diff --staged --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "持股 CSV 內容與雲端一致，無需推送。" -ForegroundColor Yellow
    exit 0
}

$ts = Get-Date -Format "yyyy-MM-dd HH:mm"
git commit -m "Update personal holdings ($ts)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n3/3 正在同步並推送至 GitHub 雲端排程..." -ForegroundColor Cyan
git pull --rebase --autostash
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

git push
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n✅ 個人持股已成功同步至 GitHub！明日起雲端 07:30 與 14:35 排程將自動監控最新持股。" -ForegroundColor Green
