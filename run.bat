@echo off
rem Starts the app: double-click, or run from a terminal.
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Creating the Python environment...
  py -3 -m venv .venv || goto :failed
)
"%PY%" -c "import fastapi, uvicorn, bs4, lxml, pdfplumber, pypdf, groq, dotenv, playwright, qdrant_client, sentence_transformers" 2>nul
if errorlevel 1 (
  echo Installing packages. The first time takes a while...
  "%PY%" -m pip install -r requirements.txt -r requirements-browser.txt || goto :failed
  "%PY%" -m playwright install chromium
)
if not exist ".env" if not defined GROQ_API_KEY (
  copy .env.example .env >nul
  echo.
  echo Created .env - put your Groq key in it, save, close Notepad, then run this file again.
  notepad .env
  exit /b 1
)
echo Open http://127.0.0.1:8002/  (press Ctrl+C here to stop)
"%PY%" -m uvicorn api.app:app --host 127.0.0.1 --port 8002
if errorlevel 1 goto :failed
exit /b 0
:failed
echo.
echo Something failed. Copy the lines above.
pause
exit /b 1
