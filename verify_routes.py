import os, sys, pathlib
ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATABASE_URL", "sqlite:///./verify_routes.db")
os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("OCR_ENGINE", "mock")
os.environ.setdefault("LOG_LEVEL", "WARNING")

from backend.app.core.config import get_settings
get_settings.cache_clear()

from backend.main import app
from fastapi.routing import APIRoute

routes_file = ROOT / "routes_verify.txt"
lines = []
for route in app.routes:
    if isinstance(route, APIRoute):
        lines.append(f"{list(route.methods)} {route.path}")

result = "\n".join(sorted(lines))
routes_file.write_text(result + "\n", encoding="utf-8")
print(f"Found {len(lines)} API routes:")
print(result)

db = ROOT / "verify_routes.db"
if db.exists():
    try: db.unlink()
    except: pass
