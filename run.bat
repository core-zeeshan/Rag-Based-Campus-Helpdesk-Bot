@echo off
title Campus Helpdesk Bot
if not exist venv\Scripts\activate.bat (
  echo Please run setup.bat first.
  pause
  exit /b 1
)
call venv\Scripts\activate.bat
echo.
echo Starting... the first start downloads a small AI model (about 80 MB), please wait.
echo When you see "Uvicorn running", open http://localhost:8000 in your browser.
echo Press Ctrl+C in this window to stop the app.
echo.
start "" http://localhost:8000
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
