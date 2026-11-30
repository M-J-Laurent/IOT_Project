@echo off
rem TEST 4: run all the analyses on the recorded data.
rem   5_analyze.cmd                 all tags of the subject
rem   5_analyze.cmd main,day2       only those tags (comma separated, no spaces)
rem Output: tables in the terminal, figures in figs\ . The last two baseline runs need 2+ tags (sessions).
call "%~dp0config.cmd"
cd /d "%ROOT%"
rem a comma separates batch arguments, so "main,day2" arrives as two of them: join them all back together
set TAGS=%~1
if "%~1"=="" goto tags_done
shift
:more_tags
if "%~1"=="" goto tags_done
set TAGS=%TAGS%,%~1
shift
goto more_tags
:tags_done
set TAGARG=
if not "%TAGS%"=="" set TAGARG=--tags %TAGS%

echo ===== 1/6 spectra: where is the signal? =====
%PY% analyze.py --subject %SUBJECT% %TAGARG% spectra
echo.
echo ===== 2/6 event detector, default settings (plots of the first 3 takes in figs\) =====
%PY% analyze.py --subject %SUBJECT% %TAGARG% detect --plot 3
echo.
echo ===== 3/6 detector settings search (Bayesian, takes a few minutes) =====
%PY% analyze.py --subject %SUBJECT% %TAGARG% detect --sweep
echo.
echo ===== 4/6 camera rest-baseline anchoring =====
%PY% analyze.py --subject %SUBJECT% %TAGARG% anchor
echo.
echo ===== 5/6 baseline models, split by recording (optimistic) =====
%PY% analyze.py --subject %SUBJECT% %TAGARG% baseline --cv recording
echo.
echo ===== 6/6 baseline models, split by session/tag (the honest one; needs 2+ tags), with and without the previous-position prior =====
%PY% analyze.py --subject %SUBJECT% %TAGARG% baseline --cv tag
%PY% analyze.py --subject %SUBJECT% %TAGARG% baseline --cv tag --prior
