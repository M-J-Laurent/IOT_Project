@echo off
rem One-time setup on Windows: makes app\.venv and installs requirements.txt. Safe to re-run.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto :install
where py >nul 2>nul
if errorlevel 1 goto :usepython
py -3 -m venv .venv
goto :check
:usepython
python -m venv .venv
:check
if not exist ".venv\Scripts\python.exe" goto :failed
:install
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed
echo.
echo Setup done. Try:  run.cmd --port fake live
goto :eof
:failed
echo.
echo Setup failed - read the messages above. Python 3.11 or newer is required.
exit /b 1
