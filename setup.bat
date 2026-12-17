@echo off
title Campus Helpdesk Bot - One-time setup
echo.
echo === Step 1/3: Checking Python ===
py -3.11 --version >nul 2>&1
if errorlevel 1 (
  python --version >nul 2>&1
  if errorlevel 1 (
    echo Python is not installed. Install Python 3.11 from https://www.python.org/downloads/
    echo IMPORTANT: tick "Add python.exe to PATH" in the installer, then run this file again.
    pause
    exit /b 1
  )
)
echo.
echo === Step 2/3: Installing packages (takes a few minutes) ===
if exist venv rmdir /s /q venv
py -3.11 -m venv venv >nul 2>&1
if errorlevel 1 python -m venv venv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo Installation failed. Check your internet connection and run setup.bat again.
  pause
  exit /b 1
)
echo.
echo === Step 3/3: Creating settings file ===
if not exist .env copy .env.example .env >nul
echo.
echo DONE. If this is your first install, open the file named ".env" with Notepad and paste
echo your Groq API key after GROQ_API_KEY= , save it, then double-click run.bat
pause
