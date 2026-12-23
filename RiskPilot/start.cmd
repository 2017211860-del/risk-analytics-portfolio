@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please follow README.md to install the project environment first.
  pause
  exit /b 1
)
if not exist "applications.csv" (
  ".venv\Scripts\python.exe" -X utf8 baseline.py --generate >nul
  if errorlevel 1 goto failed
)
echo RiskPilot   http://127.0.0.1:8765
echo Press Ctrl+C to stop.
".venv\Scripts\python.exe" -X utf8 app.py --open
if errorlevel 1 goto failed
exit /b 0
:failed
echo Startup failed. Check the message above and README.md.
pause
exit /b 1
