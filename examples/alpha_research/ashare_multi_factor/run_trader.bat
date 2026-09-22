@echo off
rem Launch VeighNa Trader with the Alpha backtester app.
rem
rem Double-click to run. No need to activate the virtual environment.
rem Dependencies live in <repo>/.venv, so the system Python stays untouched.
rem
rem If it reports the venv is missing, create it from the repository root:
rem     python -m venv .venv
rem     .venv\Scripts\python.exe -m pip install -e .
rem     .venv\Scripts\python.exe -m pip install polars scipy alphalens-reloaded scikit-learn lightgbm pyarrow
rem
rem Note: cmd does not normalize ".." inside "if exist" paths, so the repository
rem root is resolved with %%~fi first.

setlocal

rem Use UTF-8 so the Python output is not garbled on Chinese Windows.
chcp 65001 > nul

for %%i in ("%~dp0..\..\..") do set REPO_DIR=%%~fi
set VENV_PYTHON=%REPO_DIR%\.venv\Scripts\python.exe

if not exist "%VENV_PYTHON%" (
    echo.
    echo Virtual environment not found: %VENV_PYTHON%
    echo Please create it as described at the top of this file.
    echo.
    pause
    exit /b 1
)

cd /d "%~dp0"

echo Starting VeighNa Trader, the window appears after a few seconds.
echo Then open the menu and choose "Alpha回测".
echo.

"%VENV_PYTHON%" run_trader.py

if errorlevel 1 (
    echo.
    echo Startup failed, see the message above.
    pause
)

endlocal
