@echo off
set ROOT=c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai
set PYTHONPATH=%ROOT%
set DATABASE_URL=sqlite:///./test_api_final.db
set LLM_PROVIDER=mock
set LLM_API_KEY=
set OCR_ENGINE=mock
set LOG_LEVEL=WARNING
set DEBUG=false
"%ROOT%\.venv\Scripts\python.exe" "%ROOT%\run_api_tests2.py"
