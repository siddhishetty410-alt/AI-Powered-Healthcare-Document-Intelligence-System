@echo off
set ROOT=c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai
echo Installing compatible FastAPI + Starlette that works with Streamlit...
"%ROOT%\.venv\Scripts\pip.exe" install "starlette>=0.46.0,<1.0.0" "fastapi>=0.115.0,<0.120.0" --upgrade > "%ROOT%\fix_versions_out.txt" 2>&1
echo Done. Exit: %ERRORLEVEL%
