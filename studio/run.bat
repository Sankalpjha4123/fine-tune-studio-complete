@echo off
rem Starts Fine-Tune Studio on http://127.0.0.1:8800
cd /d "%~dp0"
echo Fine-Tune Studio: open http://127.0.0.1:8800 in your browser (Ctrl+C to stop)
"..\.venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8800
