@echo off
rem Shared settings for the numbered scripts. Edit the values below.
rem (Any of them can also be overridden by setting the variable in your terminal before running a script.)

if not defined SUBJECT set SUBJECT=jay
rem webcam index for --cam. On this PC: 0 = phone (Pixel virtual camera), 1 = eMeet C960 webcam, 2 = NVIDIA Broadcast.
rem (find_camera.cmd lists the names)
if not defined CAM set CAM=0
rem auto finds the XIAO by its USB vendor id; or use COM3 etc.
if not defined PORT set PORT=auto

rem Serial link speed. BAUD must equal `const uint32_t BAUD` in firmware\imu_stream\imu_stream.ino (re-upload after editing).
rem   BAUD 115200 -> RATE 104 at most     BAUD 460800 -> RATE 416     BAUD 921600 -> RATE 833 (untested on this board)
if not defined RATE set RATE=416
if not defined BAUD set BAUD=460800

rem Save the camera video with recordings and camera tests (1 = yes, 0 = no). The videos show you; they stay on this
rem computer (gitignored, not shared). Check them with:  python review_video.py <take or folder>
if not defined SAVEVIDEO set SAVEVIDEO=1
set VIDARG=
if "%SAVEVIDEO%"=="1" set VIDARG=--save-video

for %%I in ("%~dp0..") do set ROOT=%%~fI
set PY="%ROOT%\.venv\Scripts\python.exe"
