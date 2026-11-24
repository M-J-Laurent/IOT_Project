@echo off
rem Diagnostic: asks the board to time its own I2C reads, sensor output rate and serial writes (needs the latest firmware
rem uploaded) and prints what limits the sample rate. Run this when 1_speed_test.cmd reports a rate below RATE.
call "%~dp0config.cmd"
cd /d "%ROOT%"
%PY% record.py --port %PORT% --rate %RATE% --baud %BAUD% bench
