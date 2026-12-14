@echo off
set PYTHONPATH=c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai
set DATABASE_URL=sqlite:///./test_api2.db
set LLM_PROVIDER=mock
set LLM_API_KEY=
set OCR_ENGINE=mock
set LOG_LEVEL=WARNING
set DEBUG=false
"c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai\.venv\Scripts\python.exe" "c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai\run_api_tests2.py"
echo Exit code: %ERRORLEVEL%
