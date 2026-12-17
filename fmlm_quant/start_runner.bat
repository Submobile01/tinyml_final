@echo off
cd /d "%~dp0"
title FMLM quant runner - close this window to stop
set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if exist "%PYEXE%" (
  "%PYEXE%" -u runner.py
) else (
  py -3 -u runner.py
)
echo.
echo Runner exited.
pause
