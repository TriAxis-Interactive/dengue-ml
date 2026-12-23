# Example Windows Task Scheduler entry — load .env then run ops_daily.
# Daily:   .\scripts\cron_ops_daily.example.ps1 daily
# Weekly:  .\scripts\cron_ops_daily.example.ps1 weekly-hitl
# NDCU poll: .\scripts\cron_ops_daily.example.ps1 ndcu-poll
# Sunday 23:00 Asia/Colombo rehearsal (no publish):
#   .\scripts\cron_ops_daily.example.ps1 forecast-rehearsal
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$envFile = Join-Path (Get-Location) ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) { return }
        $parts = $line.Split("=", 2)
        $name = $parts[0].Trim()
        $value = $parts[1].Trim().Trim("'").Trim('"')
        if ($name) { Set-Item -Path "Env:$name" -Value $value }
    }
}

uv run python scripts/check_prod_env.py --strict
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Mode = if ($args.Count -ge 1) { $args[0] } else { "daily" }
if ($Mode -eq "daily") {
    uv run python scripts/ops_daily.py --ops-log data/processed/ops_daily.jsonl
}
elseif ($Mode -eq "weekly-hitl") {
    uv run python scripts/ops_daily.py `
        --skip-cnn `
        --hitl-pull `
        --retrain-torch `
        --hitl-min-images 12 `
        --ops-log data/processed/ops_daily.jsonl
}
elseif ($Mode -eq "ndcu-poll") {
    uv run python -m dengue_ml.data.ndcu poll
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run python -m dengue_ml.data.ndcu snapshot
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run python -m dengue_ml.forecasting.weekly score
}
elseif ($Mode -eq "forecast-rehearsal") {
    uv run python -m dengue_ml.data.ndcu poll
    uv run python -m dengue_ml.forecasting.weekly weather
    uv run python -m dengue_ml.forecasting.weekly issue
    uv run python -m dengue_ml.forecasting.weekly score
    uv run python scripts/ops_daily.py --skip-cnn --ops-log data/processed/ops_daily.jsonl
}
else {
    Write-Error "usage: cron_ops_daily.example.ps1 [daily|weekly-hitl|ndcu-poll|forecast-rehearsal]"
    exit 2
}
exit $LASTEXITCODE
