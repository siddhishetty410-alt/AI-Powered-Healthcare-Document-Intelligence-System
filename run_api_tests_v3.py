"""Run API tests and write results."""
import os, sys, io, pathlib

ROOT = pathlib.Path(r"c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai")
RESULT = ROOT / 'api_test_results.txt'

os.environ['DATABASE_URL'] = 'sqlite:///./test_api_v3.db'
os.environ['LLM_PROVIDER'] = 'mock'
os.environ['LLM_API_KEY'] = ''
os.environ['OCR_ENGINE'] = 'mock'
os.environ['LOG_LEVEL'] = 'WARNING'
os.environ['DEBUG'] = 'false'

sys.path.insert(0, str(ROOT))

from backend.app.core.config import get_settings
get_settings.cache_clear()

buf = io.StringIO()
sys.stdout = sys.stderr = buf

try:
    import pytest
    exit_code = pytest.main([
        str(ROOT / 'tests' / 'test_api.py'),
        '-v', '--tb=short', '-p', 'no:cacheprovider',
    ])
finally:
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__

out = buf.getvalue()
RESULT.write_text(out + f'\nFinal exit code: {exit_code}\n', encoding='utf-8')
print(f'API tests done. Exit: {exit_code}')

for db in ['test_api_v3.db']:
    p = ROOT / db
    if p.exists():
        try: p.unlink()
        except: pass
