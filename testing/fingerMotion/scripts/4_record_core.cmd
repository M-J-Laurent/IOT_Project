@echo off
rem TEST 3: the core data set, in order: every finger alone (45 sets), all fingers (9), hand-only/still/finger+hand (16).
rem   4_record_core.cmd [tag]        e.g.  4_record_core.cmd main     then re-mount the board and run:  4_record_core.cmd day2
rem Roughly 45-60 minutes per tag. Quit any time with q - rerunning continues where you stopped.
rem For a shorter first pass, run the recorder directly instead, e.g.:
rem   .venv\Scripts\python record.py --cam 0 session single --subject jay --speeds med --reps 5
set HERE=%~dp0
set TAG=%~1
if "%TAG%"=="" set TAG=main
call "%HERE%3_record.cmd" single %TAG%
call "%HERE%3_record.cmd" all %TAG%
call "%HERE%3_record.cmd" hand %TAG%
echo.
echo Done with tag %TAG%. Re-mount the board and repeat with a new tag (e.g. day2), then run 5_analyze.cmd
