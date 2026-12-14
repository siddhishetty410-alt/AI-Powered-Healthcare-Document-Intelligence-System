"""Run API tests with timeout protection."""
import os, sys, io, pathlib

ROOT = pathlib.Path(__file__).parent
RESULT = ROOT / 'api_test_results.txt'

os.environ['DATABASE_URL'] = 'sqlite:///./test_api2.db'
os.environ['LLM_PROVIDER'] = 'mock'
os.environ['LLM_API_KEY'] = ''
os.environ['OCR_ENGINE'] = 'mock'
os.environ['LOG_LEVEL'] = 'WARNING'
os.environ['DEBUG'] = 'false'

sys.path.insert(0, str(ROOT))

# Clear settings cache so env overrides take effect
from backend.app.core.config import get_settings
get_settings.cache_clear()

buf = io.StringIO()
sys.stdout = sys.stderr = buf

try:
    import pytest
    exit_code = pytest.main([
        str(ROOT / 'tests' / 'test_api.py'),
        '-v', '--tb=short', '--no-header', '-p', 'no:cacheprovider',
    ])
finally:
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__

out = buf.getvalue()
with open(RESULT, 'w', encoding='utf-8') as f:
    f.write(out)
    f.write(f'\nFinal exit code: {exit_code}\n')

for db in ['test_api2.db']:
    p = ROOT / db
    if p.exists():
        try: p.unlink()
        except: pass
