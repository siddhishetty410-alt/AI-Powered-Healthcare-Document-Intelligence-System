"""
Run all DocuMind AI tests and write results to test_results.txt.
Usage: python run_tests.py
"""
import os
import sys
import pathlib

# Set up environment before any app imports
os.environ['DATABASE_URL'] = 'sqlite:///./test_documind.db'
os.environ['LLM_PROVIDER'] = 'mock'
os.environ['LLM_API_KEY'] = ''
os.environ['OCR_ENGINE'] = 'mock'
os.environ['LOG_LEVEL'] = 'WARNING'
os.environ['DEBUG'] = 'false'

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))

import pytest

result_file = ROOT / 'test_results.txt'

exit_code = pytest.main([
    str(ROOT / 'tests' / 'test_validation.py'),
    str(ROOT / 'tests' / 'test_evaluation.py'),
    str(ROOT / 'tests' / 'test_extraction.py'),
    str(ROOT / 'tests' / 'test_ocr.py'),
    '-v',
    '--tb=short',
    '--no-header',
    f'--junitxml={ROOT / "test_report.xml"}',
], plugins=[])

# Write a summary to file
with open(result_file, 'w') as f:
    f.write(f'Exit code: {exit_code}\n')
    f.write('0 = all passed, 1 = failures, 5 = collection error\n')

sys.exit(exit_code)
