@echo off
rem Usage: run_paper.cmd          (plan only)
rem        run_paper.cmd --send   (send mock orders, 09:01-15:15)
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
chcp 65001 >nul
.venv\Scripts\python.exe src\update_data.py && .venv\Scripts\python.exe src\live.py && .venv\Scripts\python.exe src\paper.py %*
