@echo off
set ROOT=c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai
"%ROOT%\.venv\Scripts\pip.exe" show fastapi starlette uvicorn > "%ROOT%\versions.txt" 2>&1
