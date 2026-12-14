"""Minimal FastAPI route inclusion test."""
import os, sys, pathlib
ROOT = pathlib.Path(r"c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai")
sys.path.insert(0, str(ROOT))
os.environ['LLM_PROVIDER'] = 'mock'
os.environ['OCR_ENGINE'] = 'mock'

from fastapi import FastAPI
from fastapi.routing import APIRoute, APIRouter

# Test 1: Direct route
app1 = FastAPI()

@app1.get("/hello")
def hello(): return {"msg": "hello"}

r1 = [r for r in app1.routes if isinstance(r, APIRoute)]
print(f"Direct routes: {[(r.path, list(r.methods)) for r in r1]}")

# Test 2: Router with prefix
app2 = FastAPI()
router = APIRouter(prefix="/api")

@router.get("/test")
def test_route(): return {"ok": True}

app2.include_router(router)
r2 = [r for r in app2.routes if isinstance(r, APIRoute)]
print(f"Router routes: {[(r.path, list(r.methods)) for r in r2]}")

# Test 3: Import the actual health router
from backend.app.core.config import get_settings
get_settings.cache_clear()
from backend.app.api.health import router as hr

app3 = FastAPI()
app3.include_router(hr)
r3 = [r for r in app3.routes if isinstance(r, APIRoute)]
print(f"Health router routes: {[(r.path, list(r.methods)) for r in r3]}")

out = f"Direct: {len(r1)}\nRouter: {len(r2)}\nHealth: {len(r3)}\n"
out += f"Direct paths: {[r.path for r in r1]}\n"
out += f"Router paths: {[r.path for r in r2]}\n"
out += f"Health paths: {[r.path for r in r3]}\n"

(ROOT / "debug_min_results.txt").write_text(out, encoding="utf-8")
print(out)
