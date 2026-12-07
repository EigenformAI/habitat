# Windows (WSL2) installer for Modulo + Afterlife + Habitat.
# Checks/installs WSL2 Ubuntu, verifies NVIDIA GPU passthrough, copies the repo
# to ~/modulo-release inside WSL2 (for fast ext4 I/O and POSIX permissions),
# and runs ./install.sh.
$ErrorActionPreference = "Stop"

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    Write-Host "WSL2 is not installed. Installing WSL2 with Ubuntu (may require Admin)..." -ForegroundColor Yellow
    wsl --install -d Ubuntu
    Write-Host "`nReboot Windows if prompted, finish Ubuntu first-run setup, then re-run install.bat." -ForegroundColor Cyan
    exit 0
}

$distros = (wsl -l -q 2>$null | Where-Object { $_ -and $_.Trim() -ne "" })
if (-not $distros) {
    Write-Host "No WSL2 Linux distro found. Installing Ubuntu..." -ForegroundColor Yellow
    wsl --install -d Ubuntu
    Write-Host "`nFinish Ubuntu first-run setup (and reboot if prompted), then re-run install.bat." -ForegroundColor Cyan
    exit 0
}

Write-Host "Checking NVIDIA GPU inside WSL2..." -ForegroundColor Cyan
wsl -e bash -lc "nvidia-smi >/dev/null 2>&1"
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: nvidia-smi failed inside WSL2." -ForegroundColor Red
    Write-Host "Install the latest NVIDIA Game Ready or Studio driver on Windows (WSL2 CUDA is included automatically)." -ForegroundColor Yellow
    exit 1
}

$winRoot = $PSScriptRoot
$wslSrc = (wsl -e wslpath -u "$winRoot").Trim()
if (-not $wslSrc) {
    throw "Failed to convert  to a WSL path."
}

Write-Host "Syncing repository into WSL2 (~/modulo-release)..." -ForegroundColor Cyan
$syncCmd = @"
set -euo pipefail
mkdir -p ~/modulo-release
if command -v rsync >/dev/null 2>&1; then
  rsync -a --delete --exclude .venv --exclude .venv-train --exclude node_modules --exclude __pycache__ --exclude habitat/agents --exclude habitat/habitat.toml / ~/modulo-release/
else
  cp -a /. ~/modulo-release/
fi
cd ~/modulo-release
chmod +x install.sh
./install.sh
"@
$syncCmd = $syncCmd -replace "`r`n", "`n"
wsl -e bash -lc $syncCmd
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "`nDone! Double-click start.bat (or run .\start.bat) to launch Habitat." -ForegroundColor Green
