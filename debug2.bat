@echo off
set ROOT=c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai
set PYTHONPATH=%ROOT%
set DATABASE_URL=sqlite:///./debug2.db
set LLM_PROVIDER=mock
set OCR_ENGINE=mock
set LOG_LEVEL=WARNING
"%ROOT%\.venv\Scripts\python.exe" "%ROOT%\debug_routes2.py"
