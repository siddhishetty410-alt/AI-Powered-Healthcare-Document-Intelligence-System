@echo off
set ROOT=c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai
echo Installing stable FastAPI + Starlette...
"%ROOT%\.venv\Scripts\pip.exe" install "fastapi==0.115.5" "starlette==0.41.3" "uvicorn[standard]==0.32.1" --upgrade > "%ROOT%\fix_fastapi_out.txt" 2>&1
echo Done. Exit: %ERRORLEVEL%
