@echo off
chcp 65001 >nul
rem News-driven leader screen (news_leader.py), see SENTIMENT.md.
rem   run_news.bat news    - only save news and announcements (task AShareNewsSnapshot, every 2 hours 07:00-23:00, every day)
rem   run_news.bat report  - save news and write the report (task AShareNewsReport, Mon-Fri 08:50 and 18:30)
rem Keep this file ASCII-only: cmd misreads non-ASCII comment lines.
set PYTHONIOENCODING=utf-8
set TQDM_DISABLE=1
cd /d %~dp0
set AK=D:\WorkSpace\.venv_akshare\Scripts\python.exe
echo ===== %date% %time% %1 start
if /i "%1"=="report" (
    %AK% -u news_leader.py --quiet
) else (
    %AK% -u news_leader.py --news-only
)
echo ===== %date% %time% %1 end
