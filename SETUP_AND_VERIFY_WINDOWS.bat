@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -m pip install -r requirements.txt
  py smoke_test.py
  py verify_results.py
  py final_vehicle_demo.py external --models final_models --state idle --test-dir external_holdout --out outputs/external_review
) else (
  python -m pip install -r requirements.txt
  python smoke_test.py
  python verify_results.py
  python final_vehicle_demo.py external --models final_models --state idle --test-dir external_holdout --out outputs/external_review
)
echo.
echo SETUP / TEST RUN FINISHED. See results above.
pause
