@echo off
rem Launch VeighNa Trader for live / simulated trading with miniQMT.
rem
rem Double-click to run. No need to pick a Python interpreter.
rem The system Python does NOT have vnpy_qmt / xtquant / polars installed,
rem so running "python run_live.py" directly will fail. This launcher
rem always uses <repo>/.venv.

setlocal
chcp 65001 > nul

for %%i in ("%~dp0..\..\..") do set REPO_DIR=%%~fi
set VENV_PYTHON=%REPO_DIR%\.venv\Scripts\python.exe

if not exist "%VENV_PYTHON%" (
    echo.
    echo Virtual environment not found: %VENV_PYTHON%
    echo Create it from the repository root:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -e .
    echo     .venv\Scripts\python.exe -m pip install polars scipy alphalens-reloaded scikit-learn lightgbm pyarrow
    echo     .venv\Scripts\python.exe -m pip install vnpy_sqlite vnpy_qmt vnpy_portfoliostrategy xtquant
    echo.
    pause
    exit /b 1
)

cd /d "%~dp0"

echo Starting VeighNa Trader for live trading.
echo   1. Menu: connect QMT   account + D:\qmtApp\userdata_mini
echo   2. Menu: portfolio strategy   add AShareLiveStrategy
echo.

"%VENV_PYTHON%" run_live.py

if errorlevel 1 (
    echo.
    echo Startup failed, see the message above.
    pause
)

endlocal
