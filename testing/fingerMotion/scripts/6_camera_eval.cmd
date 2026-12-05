@echo off
rem LIVE TEST scored with the webcam: follow the on-screen instructions (about 2 minutes), then read the report.
rem Extra options are passed on, e.g.:  6_camera_eval.cmd --live-confidence 0.6
rem Calibrate the camera first (2_calibrate_camera.cmd) if the camera moved. Runs are saved in app\eval_runs\
call "%~dp0config.cmd"
cd /d "%ROOT%\..\..\app"
%PY% camera_eval.py run --cam %CAM% --port %PORT% --baud %BAUD% --rate %RATE% --subject %SUBJECT% %VIDARG% %*
