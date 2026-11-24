@echo off
rem TEST 1: can the board stream at RATE Hz over BAUD baud with no lost samples? Then: where does the signal end?
rem BEFORE running: set `const uint32_t BAUD = 460800;` in firmware\imu_stream\imu_stream.ino (or whatever config.cmd says),
rem re-upload it from the Arduino IDE and close the Serial Monitor.
rem If it fails, edit config.cmd:  RATE=208 BAUD=230400   (and the same BAUD in the firmware), or back to RATE=104 BAUD=115200.
call "%~dp0config.cmd"
cd /d "%ROOT%"
echo === Speed test: %RATE% Hz at %BAUD% baud (firmware BAUD must match) ===
echo Do one middle-finger curl/open set. Check the report says "lost lines: 0" and about %RATE% Hz.
echo.
%PY% record.py --port %PORT% --rate %RATE% --baud %BAUD% one --subject %SUBJECT% --fingers middle --path 0-100-0 --reps 5 --speed med --tag speedtest
if errorlevel 1 goto :fail
echo.
echo === Where does the energy end? ===
%PY% analyze.py --subject %SUBJECT% --tags speedtest spectra
echo.
echo Figure: figs\spectra_%RATE%Hz.png   (look at the 'content ends near ... Hz' lines above)
goto :eof
:fail
echo.
echo Recording failed - read the message above. Common fixes are in the comments at the top of this script.
exit /b 1
