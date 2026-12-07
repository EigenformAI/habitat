@echo off
setlocal
wsl -e bash -lc "test -x ~/modulo-release/habitat/.venv/bin/habitat"
if errorlevel 1 (
    echo Habitat is not installed in WSL2 yet. Run install.bat first.
    pause
    exit /b 1
)

echo Starting Habitat in WSL2...
echo Opening http://127.0.0.1:8080 in your browser (Ctrl+C here to stop).
start "" /min cmd /c "timeout /t 4 /nobreak >nul && start http://127.0.0.1:8080"
wsl -e bash -lc "cd ~/modulo-release/habitat && .venv/bin/habitat up"
