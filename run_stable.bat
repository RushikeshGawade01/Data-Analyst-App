@echo off
echo ========================================
echo   Data Analyst Flask App (Stable Mode)
echo ========================================
echo.
echo Starting server...
echo Server will run at: http://127.0.0.1:5000
echo Press Ctrl+C to stop the server
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found!
    echo Please install Python and try again.
    pause
    exit /b 1
)

REM Install waitress if not available
echo Checking waitress...
python -c "import waitress" >nul 2>&1
if errorlevel 1 (
    echo Installing waitress...
    pip install waitress
    if errorlevel 1 (
        echo ERROR: Failed to install waitress
        pause
        exit /b 1
    )
)

REM Start the server
echo Starting server...
python -m waitress --listen=127.0.0.1:5000 app:app

REM If we get here, server stopped
echo.
echo Server stopped.
pause

