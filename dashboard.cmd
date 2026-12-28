@echo off
rem Opens the mock trading status page in the browser. Read-only: it never sends orders.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" src\dashboard.py
