@echo off
cd /d "%~dp0"
python clean_demo_gui.py
if errorlevel 1 (
  echo.
  echo If packages are missing, run: py -m pip install -r requirements.txt
  pause
)
