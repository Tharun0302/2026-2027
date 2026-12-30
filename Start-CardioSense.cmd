@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto setup
if not exist "frontend\dist\index.html" call npm.cmd run build
if not exist "frontend\dist\index.html" goto setup
".venv\Scripts\python.exe" -m alembic upgrade head
if errorlevel 1 goto setup
echo CardioSense - open http://127.0.0.1:8000 in your browser
".venv\Scripts\python.exe" -m uvicorn backend.main:app --port 8000
if errorlevel 1 pause
exit /b
:setup
echo Check setup in README.md and resolve any errors above.
pause
