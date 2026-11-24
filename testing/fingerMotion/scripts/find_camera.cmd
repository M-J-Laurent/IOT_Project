@echo off
rem Shows each camera the PC can open, labelled with its index, so you can pick the webcam (not the phone).
rem Then set CAM=<index> in scripts\config.cmd.
call "%~dp0config.cmd"
cd /d "%ROOT%"
%PY% record.py cams
