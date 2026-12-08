@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || goto failed
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PY=%CD%\.windows-venv\Scripts\python.exe"
if not defined MODULO_VECTORS_DIR set "MODULO_VECTORS_DIR=%CD%\habitat\native-windows\vectors"
set "UV=uv.exe"
where.exe /q uv.exe || call :install_uv || goto failed
if not exist "%PY%" (
    "%UV%" venv --python 3.12 ".windows-venv" || goto failed
)
echo Installing CUDA PyTorch and the local Habitat inference packages...
rem This PEFT release supports Habitat's Transformers 4.51 series.
"%UV%" pip install --python "%PY%" --torch-backend cu128 "torch==2.7.1+cu128" "peft==0.15.2" -e ".\afterlife" -e ".\modulo" -e ".\habitat" || goto failed
"%PY%" -P "%~dp0habitat\scripts\check_cuda.py" || goto failed
"%PY%" -P -m habitat.cli --config "habitat\native-windows\profile.toml" init || goto failed
"%PY%" -P -m habitat.cli --config "habitat\native-windows\profile.toml" up || goto failed
exit /b 0
:failed
echo Native Habitat did not finish. See the first error above.
if not "%MODULO_UNATTENDED%"=="1" pause
exit /b 1

:install_uv
set "UV=%USERPROFILE%\.local\bin\uv.exe"
if exist "%UV%" exit /b 0
echo Installing uv...
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "$ErrorActionPreference = 'Stop'; $env:UV_INSTALL_DIR = [IO.Directory]::CreateDirectory((Split-Path -Parent $env:UV)).FullName; $env:UV_NO_MODIFY_PATH = '1'; Invoke-RestMethod -UseBasicParsing 'https://astral.sh/uv/install.ps1' | Invoke-Expression"
if not errorlevel 1 if exist "%UV%" exit /b 0
echo Could not install uv. See https://docs.astral.sh/uv/getting-started/installation/ to install it manually.
exit /b 1
