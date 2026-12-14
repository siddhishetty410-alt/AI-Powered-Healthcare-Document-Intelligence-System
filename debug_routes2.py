"""Debug: does importing backend.main give us a fully-routed app?"""
import os, sys, pathlib

ROOT = pathlib.Path(r"c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai")
sys.path.insert(0, str(ROOT))
os.environ['DATABASE_URL'] = 'sqlite:///./debug2.db'
os.environ['LLM_PROVIDER'] = 'mock'
os.environ['OCR_ENGINE'] = 'mock'
os.environ['LOG_LEVEL'] = 'WARNING'

from backend.app.core.config import get_settings
get_settings.cache_clear()

# Import and create fresh
from backend.main import create_app
app = create_app()

from fastapi.routing import APIRoute
routes = [r for r in app.routes if isinstance(r, APIRoute)]

results = [f"Routes in fresh create_app(): {len(routes)}"]
for r in routes:
    results.append(f"  {sorted(r.methods)} {r.path}")

out = "\n".join(results)
print(out)

out_file = ROOT / "debug_routes2_results.txt"
out_file.write_text(out + "\n", encoding="utf-8")

for db in ["debug2.db"]:
    p = ROOT / db
    if p.exists():
        try: p.unlink()
        except: pass
