@echo off
rem One-time setup: creates .venv and installs the requirements. Safe to re-run.
call "%~dp0config.cmd"
cd /d "%ROOT%"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
%PY% -m pip install -r requirements.txt
echo.
echo Setup done. Next: 1_speed_test.cmd
