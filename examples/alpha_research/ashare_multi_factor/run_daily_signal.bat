@echo off
rem Daily signal production, meant to be run by Windows Task Scheduler.
rem
rem Updates market data, recomputes factors and the walk-forward signal,
rem validates the result and atomically replaces the signal the live
rem strategy reads. See run_daily_signal.py for the full rationale.
rem
rem Output goes to <lab>\log\daily_signal_<date>.log so the scheduler
rem history is not the only record of what happened.

setlocal
chcp 65001 > nul

for %%i in ("%~dp0..\..\..") do set REPO_DIR=%%~fi
set VENV_PYTHON=%REPO_DIR%\.venv\Scripts\python.exe
set LAB_DIR=D:\WorkSpace\alpha_lab\ashare10y
set LOG_DIR=%LAB_DIR%\log

rem Force UTF-8 on stdout/stderr for this process tree. chcp only changes the
rem console code page; Python picks its stdout encoding from the locale (cp936)
rem when redirected to a file, so the log came out GBK and mixed with subprocess
rem output. PYTHONIOENCODING touches only the streams -- PYTHONUTF8 would also
rem change open()'s default encoding, which could break a dependency that reads
rem its own GBK config files.
set PYTHONIOENCODING=utf-8

if not exist "%VENV_PYTHON%" (
    echo Virtual environment not found: %VENV_PYTHON%
    exit /b 1
)

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

rem Local date as YYYYMMDD. Avoid %%date%% because its format depends on
rem the regional settings, which differ between interactive and task runs.
for /f %%d in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd"') do set TODAY=%%d

cd /d "%~dp0"

set LOG_FILE=%LOG_DIR%\daily_signal_%TODAY%.log

"%VENV_PYTHON%" run_daily_signal.py --lab "%LAB_DIR%" %* >> "%LOG_FILE%" 2>&1
set RESULT=%ERRORLEVEL%

echo [%TODAY%] run_daily_signal exit=%RESULT%  log=%LOG_FILE%

endlocal & exit /b %RESULT%
