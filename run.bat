@echo off
cd /d "%~dp0"
echo ==========================================
echo   LoanWise AI - One-Click Launcher
echo ==========================================

set "PY=C:\Users\HP\AppData\Local\Python\pythoncore-3.15-64\python.exe"
if not exist "%PY%" set "PY=python"

echo [1/3] Installing dependencies...
"%PY%" -m pip install -r requirements.txt --quiet

echo [2/3] Training ML models (if needed)...
if not exist "ml\artifacts\active_version.txt" (
    "%PY%" -m ml.train
)

echo [3/3] Starting LoanWise AI server at http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
"%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
