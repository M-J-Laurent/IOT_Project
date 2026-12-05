@echo off
rem Guided recording session (resumable: finished sets are skipped).
rem   3_record.cmd <protocol> [tag]
rem   protocols: single | all | combos | hand | gesture | calib
rem   tag: session folder, default "main". Use a NEW tag (day2, remounted, ...) after taking the board off and putting it back.
rem The camera is used for finger protocols; it is left off for hand and gesture (the hand leaves the camera's view).
call "%~dp0config.cmd"
cd /d "%ROOT%"
set PROTO=%~1
set TAG=%~2
if "%PROTO%"=="" goto :usage
if "%TAG%"=="" set TAG=main
set CAMARG=--cam %CAM%
if /i "%PROTO%"=="hand" set CAMARG=
if /i "%PROTO%"=="gesture" set CAMARG=
echo === %PROTO% into data\%SUBJECT%\%TAG%   [%RATE% Hz, %BAUD% baud, camera: %CAMARG%] ===
%PY% record.py --port %PORT% --rate %RATE% --baud %BAUD% %CAMARG% %VIDARG% session %PROTO% --subject %SUBJECT% --tag %TAG%
goto :eof
:usage
echo usage: 3_record.cmd ^<single^|all^|combos^|hand^|gesture^|calib^> [tag]
exit /b 1
