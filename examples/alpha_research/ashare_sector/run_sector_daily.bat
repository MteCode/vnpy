@echo off
chcp 65001 >nul
rem Daily sector/limit-up/minute data job, scheduled task AShareSectorData (Mon-Fri 17:30).
rem See README.md. Keep this file ASCII-only: cmd misreads non-ASCII comment lines.
set PYTHONIOENCODING=utf-8
cd /d %~dp0
set PY=D:\WorkSpace\vnpy\.venv\Scripts\python.exe
set AK=D:\WorkSpace\.venv_akshare\Scripts\python.exe
echo ===== %date% %time% start
%PY% -u snapshot_qmt_sector.py
%AK% -u download_em_sector.py
%PY% -u import_qmt_minute.py --periods 1m 5m
%PY% -u import_qmt_minute.py --periods 1m 5m --kinds etf cb
%PY% -u ..\ashare_multi_factor\download_tushare_all.py --only top_list top_inst block_trade hk_hold margin_detail moneyflow
echo ===== %date% %time% end
