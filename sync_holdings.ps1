<#
.SYNOPSIS
  一鍵驗證並同步個人長／短線持股與清倉紀錄 CSV 至 GitHub 雲端排程（sync_holdings.ps1）。
.DESCRIPTION
  每次買賣成交並修改下列任一檔案後執行本腳本：
    long_term_holdings.csv、short_term_holdings.csv、long_term_trades_log.csv、short_term_trades_log.csv
    1. 驗證 CSV 必要欄位，並執行 etf_tracker.py 與 short_term_exit_monitor.py 確認損益計算無誤
    2. 自動 git add / commit / pull --rebase / push 至 GitHub，確保隔日 07:45 與 14:30 雲端排程同步最新持股
       （推送後 update_webapp.yml 會自動重建 Web App 資料）
.PARAMETER SkipValidation
  略過需要連網的 etf_tracker.py／short_term_exit_monitor.py 驗證（僅做 CSV 欄位檢查）
#>
param([switch]$SkipValidation)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $cmd) { Write-Error "找不到 Python（.venv 或系統 python 皆不存在）"; exit 1 }
    $py = $cmd.Source
    Write-Host "提示：未找到 .venv，改用系統 Python：$py" -ForegroundColor Yellow
}

$TrackedFiles = @("long_term_holdings.csv", "short_term_holdings.csv", "long_term_trades_log.csv", "short_term_trades_log.csv")
$RequiredCols = @{
    "long_term_holdings.csv"   = @("代號", "名稱", "股數", "買進均價", "進場日")
    "short_term_holdings.csv"  = @("代號", "名稱", "股數", "買進均價", "進場日")
    "long_term_trades_log.csv" = @("代號", "名稱", "股數", "買進均價", "賣出均價", "進場日", "出場日")
    "short_term_trades_log.csv" = @("代號", "名稱", "股數", "買進均價", "賣出均價", "進場日", "出場日")
}

Write-Host "1/3 正在驗證持股與清倉紀錄 CSV..." -ForegroundColor Cyan
foreach ($f in $TrackedFiles) {
    if (-not (Test-Path $f)) { continue }
    $header = (Get-Content $f -TotalCount 1 -Encoding UTF8).TrimStart([char]0xFEFF)
    $cols = $header.Split(",") | ForEach-Object { $_.Trim() }
    $missing = $RequiredCols[$f] | Where-Object { $cols -notcontains $_ }
    if ($missing) { Write-Error "$f 缺少必要欄位：$($missing -join ', ')"; exit 1 }
    Write-Host "  ✓ $f" -ForegroundColor DarkGreen
}

if (-not $SkipValidation) {
    & $py -u etf_tracker.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $py -u short_term_exit_monitor.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "`n2/3 正在檢查持股異動並提交至 Git..." -ForegroundColor Cyan
$existing = $TrackedFiles | Where-Object { Test-Path $_ }
git add -- $existing
git diff --staged --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "持股與清倉紀錄 CSV 內容與雲端一致，無需推送。" -ForegroundColor Yellow
    exit 0
}

$ts = Get-Date -Format "yyyy-MM-dd HH:mm"
git commit -m "Update personal holdings / trade logs ($ts)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n3/3 正在同步並推送至 GitHub 雲端排程..." -ForegroundColor Cyan
git pull --rebase --autostash
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

git push
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n✅ 個人持股與清倉紀錄已成功同步至 GitHub！明日起雲端 07:45 與 14:30 排程將自動監控最新持股。" -ForegroundColor Green
