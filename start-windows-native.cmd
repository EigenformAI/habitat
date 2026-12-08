@echo off
setlocal
cd /d "%~dp0" || goto failed
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PY=%CD%\.windows-venv\Scripts\python.exe"
if not defined MODULO_VECTORS_DIR set "MODULO_VECTORS_DIR=%CD%\habitat\native-windows\vectors"
where uv >nul 2>nul || (echo Install uv from https://docs.astral.sh/uv/ and retry. & goto failed)
if not exist "%PY%" (
    uv venv --python 3.12 ".windows-venv" || goto failed
)
echo Installing CUDA PyTorch and the local Habitat inference packages...
rem This PEFT release supports Habitat's Transformers 4.51 series.
uv pip install --python "%PY%" --torch-backend cu128 "torch==2.7.1+cu128" "peft==0.15.2" -e ".\afterlife" -e ".\modulo" -e ".\habitat" || goto failed
"%PY%" -P "%~dp0habitat\scripts\check_cuda.py" || goto failed
"%PY%" -P -m habitat.cli --config "habitat\native-windows\profile.toml" init || goto failed
"%PY%" -P -m habitat.cli --config "habitat\native-windows\profile.toml" up || goto failed
exit /b 0
:failed
echo Native Habitat did not finish. See the first error above.
if not "%MODULO_UNATTENDED%"=="1" pause
exit /b 1
