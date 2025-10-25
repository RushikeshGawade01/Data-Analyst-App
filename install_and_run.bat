@echo off
echo ========================================
echo   Data Analyst Flask App - Installer
echo ========================================
echo.
echo This will install all required packages and start the app.
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found!
    echo Please install Python from https://python.org first.
    pause
    exit /b 1
)

echo Installing required packages...
echo This may take a few minutes...
echo.

REM Install all required packages
pip install flask pandas numpy scikit-learn matplotlib seaborn openpyxl waitress

if errorlevel 1 (
    echo ERROR: Failed to install packages
    echo Please check your internet connection and try again.
    pause
    exit /b 1
)

echo.
echo Packages installed successfully!
echo Starting the app...
echo.
echo Server will run at: http://127.0.0.1:5000
echo Press Ctrl+C to stop the server
echo.

REM Start the server
python app.py

REM If we get here, server stopped
echo.
echo Server stopped.
pause
