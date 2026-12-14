"""Run tests and save results to a file."""
import os
import sys
import pathlib
import io

ROOT = pathlib.Path(__file__).parent
result_file = ROOT / 'test_results.txt'

os.environ['DATABASE_URL'] = 'sqlite:///./test_documind.db'
os.environ['LLM_PROVIDER'] = 'mock'
os.environ['LLM_API_KEY'] = ''
os.environ['OCR_ENGINE'] = 'mock'
os.environ['LOG_LEVEL'] = 'WARNING'

sys.path.insert(0, str(ROOT))

# Capture stdout/stderr
buf = io.StringIO()
old_stdout = sys.stdout
old_stderr = sys.stderr
sys.stdout = buf
sys.stderr = buf

try:
    import pytest
    exit_code = pytest.main([
        str(ROOT / 'tests' / 'test_validation.py'),
        str(ROOT / 'tests' / 'test_evaluation.py'),
        str(ROOT / 'tests' / 'test_extraction.py'),
        str(ROOT / 'tests' / 'test_ocr.py'),
        '-v',
        '--tb=short',
        '--no-header',
        '-p', 'no:cacheprovider',
    ])
finally:
    sys.stdout = old_stdout
    sys.stderr = old_stderr

output = buf.getvalue()

with open(result_file, 'w', encoding='utf-8') as f:
    f.write(output)
    f.write(f'\n\nExit code: {exit_code}\n')

print(f"Tests done. Exit code: {exit_code}. Results in test_results.txt")
print(f"Result file size: {result_file.stat().st_size} bytes")
