@echo off
REM setup_windows.bat
setlocal
cd /d "%~dp0"

echo ======================================================
echo Local Statistical Analysis Workbench - Setup
echo ======================================================

where py >nul 2>nul
if errorlevel 1 (
    echo Python Launcher 'py' was not found. Install Python 3.11 64-bit and enable the Python Launcher.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the project virtual environment with Python 3.11...
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo Could not create a Python 3.11 environment. Confirm Python 3.11 is installed.
        pause
        exit /b 1
    )
) else (
    echo Existing project virtual environment found.
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 goto :failed
python -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo Setup completed. Use run_windows.bat to launch the app.
pause
exit /b 0

:failed
echo.
echo Setup failed. Review the error above and check network access to install Python packages.
pause
exit /b 1
