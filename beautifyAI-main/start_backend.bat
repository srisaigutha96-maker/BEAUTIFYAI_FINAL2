@echo off
echo Starting BeautifyAI Backend Services...

:: Start the Python FastAPI server in a new command window
echo Launching Python FastAPI Server (Port 8000)...
start "BeautifyAI FastAPI Server" cmd /k "cd backend && uvicorn app:app --host 127.0.0.1 --port 8000 --reload"

:: Start the Node.js Express gateway in the current command window
echo Launching Node.js Express Gateway (Port 3001)...
cd backend
npm start

pause
