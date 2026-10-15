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
set LAB_DIR=D:\WorkSpace\alpha_lab\ashare10y_v2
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

rem Runs in a visible window so progress can be watched live. Closing the
rem window kills the job (that is what happened at 17:00 on 2026-10-14),
rem hence the title and the banner.
title 每日信号生产 - 运行中，请勿关闭（约90分钟，关闭会中断任务）
echo ============================================================
echo   每日信号生产运行中，约 90 分钟，请勿关闭本窗口
echo   关闭窗口会中断任务，当晚的信号就生成不了
echo   日志同时写入 %LOG_DIR%\daily_signal_%TODAY%.log
echo ============================================================
echo.

set LOG_FILE=%LOG_DIR%\daily_signal_%TODAY%.log

rem The script prints to the window and writes the log file itself, so the
rem progress is visible when run in the foreground.
"%VENV_PYTHON%" run_daily_signal.py --lab "%LAB_DIR%" %*
set RESULT=%ERRORLEVEL%

echo.
if "%RESULT%"=="0" (echo   完成，可以关闭本窗口) else (echo   失败，退出码 %RESULT%，详见日志 %LOG_FILE%)
title 每日信号生产 - 已结束（退出码 %RESULT%），可以关闭
rem Leave the result on screen for a while, then close by itself so the
rem task does not stay "running" into the next day.
timeout /t 600

endlocal & exit /b %RESULT%
