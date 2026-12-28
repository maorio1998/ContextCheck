@echo off
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 (
  python -B app.py --open
) else (
  py -3 -B app.py --open
)
if errorlevel 1 pause
