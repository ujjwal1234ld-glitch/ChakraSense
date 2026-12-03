@echo off
cd /d "%~dp0"
python forecast\app.py
if errorlevel 1 pause
