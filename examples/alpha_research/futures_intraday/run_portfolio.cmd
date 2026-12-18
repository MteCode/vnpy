@echo off
cd /d "%~dp0"
"..\..\..\.venv\Scripts\python.exe" run_portfolio.py
if errorlevel 1 pause
