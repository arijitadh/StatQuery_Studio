@echo off
REM run_windows.bat
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Project environment not found. Run setup_windows.bat first.
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
python main.py
if errorlevel 1 (
    echo.
    echo Application exited with an error. Review the message above.
    pause
)
