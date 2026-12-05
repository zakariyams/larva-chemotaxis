$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonPath = Join-Path $projectRoot ".venv\Scripts\python.exe"
$dashboardIndex = Join-Path $projectRoot "dashboard\dist\index.html"

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw "Python environment not found. Follow the setup instructions in README.md first."
}

if (-not (Test-Path -LiteralPath $dashboardIndex)) {
    throw "Dashboard build not found. Run 'pnpm install' and 'pnpm run build' inside dashboard/."
}

$sourceDir = Join-Path $projectRoot "dashboard\src"
$builtAt = (Get-Item -LiteralPath $dashboardIndex).LastWriteTime
$newestSource = Get-ChildItem -LiteralPath $sourceDir -Recurse -File | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($newestSource -and $newestSource.LastWriteTime -gt $builtAt) {
    Write-Host "WARNING: the dashboard build is older than dashboard\src ($($newestSource.Name) changed)." -ForegroundColor Yellow
    Write-Host "         The browser will show the previous UI. Rebuild with: cd dashboard; pnpm run build; cd .." -ForegroundColor Yellow
}

Write-Host "Drosophila Navigation Lab: http://127.0.0.1:8000" -ForegroundColor Cyan
& $pythonPath (Join-Path $projectRoot "dashboard_api.py")
