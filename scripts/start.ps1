# ImageVault AI - start backend (serves built UI at http://127.0.0.1:8765). Use -Dev for Vite hot reload on :5173.
param([switch]$Dev)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
if ($Dev) {
    Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "cd /d `"$root\frontend`" && npm run dev" -WindowStyle Minimized
    Write-Host "Frontend dev server: http://localhost:5173"
} elseif (-not (Test-Path "frontend\dist\index.html")) {
    Write-Host "Building frontend..."
    Push-Location frontend; npm run build; Pop-Location
}
Write-Host "Backend: http://127.0.0.1:8765  (Ctrl+C to stop)"
& $py -m uvicorn imagevault.api.app:app --app-dir backend --host 127.0.0.1 --port 8765
