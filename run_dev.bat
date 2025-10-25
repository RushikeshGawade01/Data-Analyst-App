@echo off
echo ========================================
echo   Data Analyst Flask App (Dev Mode)
echo ========================================
echo.
echo Starting server with auto-reload...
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

REM Check if Flask is available
python -c "import flask" >nul 2>&1
if errorlevel 1 (
    echo Installing Flask...
    pip install flask
    if errorlevel 1 (
        echo ERROR: Failed to install Flask
        pause
        exit /b 1
    )
)

REM Start the server
echo Starting server...
set FLASK_APP=app.py
set FLASK_ENV=development
python -m flask run --host=127.0.0.1 --port=5000

REM If we get here, server stopped
echo.
echo Server stopped.
pause

