"""Run only unit tests (no API/TestClient) and save results."""
import os, sys, io, pathlib

ROOT = pathlib.Path(__file__).parent
RESULT = ROOT / 'unit_test_results.txt'

os.environ['DATABASE_URL'] = 'sqlite:///./test_unit.db'
os.environ['LLM_PROVIDER'] = 'mock'
os.environ['LLM_API_KEY'] = ''
os.environ['OCR_ENGINE'] = 'mock'
os.environ['LOG_LEVEL'] = 'WARNING'
os.environ['DEBUG'] = 'false'

sys.path.insert(0, str(ROOT))

buf = io.StringIO()
sys.stdout = sys.stderr = buf

try:
    import pytest
    exit_code = pytest.main([
        str(ROOT / 'tests' / 'test_validation.py'),
        str(ROOT / 'tests' / 'test_evaluation.py'),
        str(ROOT / 'tests' / 'test_extraction.py'),
        str(ROOT / 'tests' / 'test_ocr.py'),
        '-v', '--tb=short', '--no-header', '-p', 'no:cacheprovider',
    ])
finally:
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__

out = buf.getvalue()
with open(RESULT, 'w', encoding='utf-8') as f:
    f.write(out)
    f.write(f'\nFinal exit code: {exit_code}\n')

for db in ['test_unit.db']:
    p = ROOT / db
    if p.exists():
        try: p.unlink()
        except: pass
