@echo off
set ROOT=c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai
set PYTHONPATH=%ROOT%
set DATABASE_URL=sqlite:///./test_minimal_api.db
set LLM_PROVIDER=mock
set LLM_API_KEY=
set OCR_ENGINE=mock
set LOG_LEVEL=WARNING
"%ROOT%\.venv\Scripts\python.exe" "%ROOT%\minimal_api_test.py"
