"""Debug route registration step by step."""
import os, sys, pathlib

ROOT = pathlib.Path(r"c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai")
sys.path.insert(0, str(ROOT))
os.environ['DATABASE_URL'] = 'sqlite:///./debug_routes.db'
os.environ['LLM_PROVIDER'] = 'mock'
os.environ['OCR_ENGINE'] = 'mock'
os.environ['LOG_LEVEL'] = 'WARNING'

from backend.app.core.config import get_settings
get_settings.cache_clear()

results = []

# Step 1: Import routers directly
try:
    from backend.app.api.health import router as hr
    from backend.app.api.documents import router as dr
    from backend.app.api.evaluation import router as er
    from backend.app.api.rag import router as rr
    results.append(f"OK Routers imported")
    results.append(f"  health routes:     {[r.path for r in hr.routes]}")
    results.append(f"  documents routes:  {[r.path for r in dr.routes]}")
    results.append(f"  evaluation routes: {[r.path for r in er.routes]}")
    results.append(f"  rag routes:        {[r.path for r in rr.routes]}")
except Exception as e:
    results.append(f"FAIL Router import: {e}")
    import traceback
    results.append(traceback.format_exc())

# Step 2: Import the full app
try:
    from backend.main import app, create_app
    from fastapi.routing import APIRoute
    routes = [r for r in app.routes if isinstance(r, APIRoute)]
    results.append(f"\nOK app.routes count: {len(routes)}")
    for r in routes:
        results.append(f"  {list(r.methods)} {r.path}")
except Exception as e:
    results.append(f"FAIL app import: {e}")
    import traceback
    results.append(traceback.format_exc())

out = "\n".join(results)
print(out)

out_file = ROOT / "debug_routes_results.txt"
out_file.write_text(out + "\n", encoding="utf-8")

# cleanup
for db in ["debug_routes.db"]:
    p = ROOT / db
    if p.exists():
        try: p.unlink()
        except: pass
