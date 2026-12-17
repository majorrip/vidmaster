@echo off
cd /d "%~dp0"
echo Starting vidmaster web UI (first start can take 20-30 seconds)...
"%~dp0.venv\Scripts\vidmaster.exe" ui
echo.
echo The UI stopped. Copy any error above and send it to Claude.
pause
