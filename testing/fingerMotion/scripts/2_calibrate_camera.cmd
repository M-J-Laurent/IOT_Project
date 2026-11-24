@echo off
rem TEST 2: camera calibration (fist, relaxed rest, wide open with knuckles bent back) then a live check.
rem Redo whenever the camera, lighting or your sitting position changes.
call "%~dp0config.cmd"
cd /d "%ROOT%"
%PY% record.py --cam %CAM% camcalib --subject %SUBJECT%
if errorlevel 1 exit /b 1
echo.
echo === Live check for 45 s: fist should read ~0, relaxed ~0.5, wide open ~1. (Ctrl+C is fine if you want to stop early.) ===
%PY% record.py --cam %CAM% camcheck --subject %SUBJECT% --seconds 45
