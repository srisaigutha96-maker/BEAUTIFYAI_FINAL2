@echo off
echo Starting BeautifyAI FastAPI Backend...
cd /d "%~dp0"
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
pause
