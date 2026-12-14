"""Run API endpoint tests and save results."""
import os, sys, io, pathlib

ROOT = pathlib.Path(__file__).parent
result_file = ROOT / 'api_test_results.txt'

os.environ['DATABASE_URL'] = 'sqlite:///./test_api_documind.db'
os.environ['LLM_PROVIDER'] = 'mock'
os.environ['LLM_API_KEY'] = ''
os.environ['OCR_ENGINE'] = 'mock'
os.environ['LOG_LEVEL'] = 'WARNING'
os.environ['DEBUG'] = 'false'

sys.path.insert(0, str(ROOT))

buf = io.StringIO()
old_stdout, old_stderr = sys.stdout, sys.stderr
sys.stdout = sys.stderr = buf

try:
    import pytest
    exit_code = pytest.main([
        str(ROOT / 'tests' / 'test_api.py'),
        '-v', '--tb=short', '--no-header', '-p', 'no:cacheprovider',
    ])
finally:
    sys.stdout = old_stdout
    sys.stderr = old_stderr

output = buf.getvalue()
with open(result_file, 'w', encoding='utf-8') as f:
    f.write(output)
    f.write(f'\nExit code: {exit_code}\n')

# Cleanup
db = ROOT / 'test_api_documind.db'
if db.exists():
    try: db.unlink()
    except: pass

print(f"API tests done. Exit: {exit_code}")
