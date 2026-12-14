"""Run the full DocuMind AI test suite and write results to all_test_results.txt."""
import os, sys, io, pathlib

ROOT = pathlib.Path(__file__).parent
RESULT = ROOT / 'all_test_results.txt'

# Must be set before any app module is imported
os.environ['DATABASE_URL'] = 'sqlite:///./test_all_documind.db'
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
        str(ROOT / 'tests'),
        '-v', '--tb=short', '--no-header', '-p', 'no:cacheprovider',
    ])
finally:
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__

out = buf.getvalue()
with open(RESULT, 'w', encoding='utf-8') as f:
    f.write(out)
    f.write(f'\n\nFinal exit code: {exit_code}  (0=all passed, 1=failures)\n')

# Clean up test DB
for db in ['test_all_documind.db', 'test_documind.db']:
    p = ROOT / db
    if p.exists():
        try: p.unlink()
        except: pass

print(f'Done. Exit: {exit_code}. See all_test_results.txt')
