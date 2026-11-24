@echo off
rem Starts the PhishGuard web app on this computer.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python serve.py
pause