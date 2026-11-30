# ImageVault AI - install/update project dependencies (reuses existing .venv and CUDA PyTorch).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating .venv (Python 3.12 required)..."
    py -3.12 -m venv .venv
    Write-Warning "New venv: install CUDA PyTorch first: .venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128"
}
$py = ".venv\Scripts\python.exe"
# requirements.txt intentionally excludes torch/torchvision so the verified CUDA build is never replaced.
& $py -m pip install -r backend\requirements.txt
Push-Location frontend
npm install
npm run build
Pop-Location
& $py -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
Write-Host "Install complete. Run scripts\start.ps1"
