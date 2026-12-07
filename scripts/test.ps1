param(
    [switch]$IncludeUI
)
$ErrorActionPreference = "Stop"

Write-Host "==> Running Argus Phase 1 test suite..." -ForegroundColor Cyan
uv run pytest
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($IncludeUI) {
    Write-Host "==> Building React UI..." -ForegroundColor Cyan
    Push-Location platform/ui
    try {
        npm run build
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } finally {
        Pop-Location
    }
}

Write-Host "==> All checks passed!" -ForegroundColor Green
