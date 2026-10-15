@echo off
rem QMT 全部数据下载：分钟线/日线 -> 财务/股本/板块 -> 分笔，依次进行，可断点续传
rem 每一步到 08:30 自动停下，把 miniQMT 让给实盘；没下完的下次再运行本文件接着下
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title QMT 全部数据下载 - 运行中（08:30 自动停止）
cd /d %~dp0
set PY=D:\WorkSpace\vnpy\.venv\Scripts\python.exe
%PY% -u download_minute_qmt.py --periods 1m 5m 1d
%PY% -u download_qmt_misc.py
%PY% -u download_minute_qmt.py --periods tick
echo.
echo QMT 数据下载本轮结束
