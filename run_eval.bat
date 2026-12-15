@echo off
rem Start run.bat first and leave it open. Extra options are passed on, e.g. run_eval.bat --limit 3
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
set PYTHONUTF8=1
"%PY%" scripts\eval_50.py %*
pause
