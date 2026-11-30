@echo off
rem Runs the app with its own venv, no activation needed:  run.cmd live     run.cmd --port fake live --fingers trained
if not exist "%~dp0.venv\Scripts\python.exe" goto :nosetup
pushd "%~dp0"
".venv\Scripts\python.exe" glovesense.py %*
set ERR=%ERRORLEVEL%
popd
exit /b %ERR%
:nosetup
echo No app\.venv yet. Run setup.cmd first.
exit /b 1
