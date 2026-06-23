Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Set-Location -LiteralPath $PSScriptRoot
$Python = Join-Path $PSScriptRoot "..\venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    $Python = "python"
}
& $Python -m uvicorn live_count_app:app --host 0.0.0.0 --port 18091
