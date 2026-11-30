@echo off
rem DEMO VIDEO: your hand (webcam) next to the live 3D hand. Press v to start/stop recording, q to quit. No sound.
rem Extra options are passed on, e.g.:  7_demo.cmd --mirror      Videos are saved in app\demos
call "%~dp0config.cmd"
cd /d "%ROOT%\..\..\app"
%PY% demo_record.py --cam %CAM% --port %PORT% %*
