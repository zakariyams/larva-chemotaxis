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

Write-Host "Drosophila Navigation Lab: http://127.0.0.1:8000" -ForegroundColor Cyan
& $pythonPath (Join-Path $projectRoot "dashboard_api.py")
