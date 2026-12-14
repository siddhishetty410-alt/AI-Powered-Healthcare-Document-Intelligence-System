import sys
import os

results = []
mods = [
    'pandas', 'sklearn', 'faiss', 'rank_bm25', 'streamlit',
    'sentence_transformers', 'pytesseract', 'fastapi', 'sqlalchemy',
    'pydantic_settings', 'openai', 'reportlab', 'fitz', 'cv2'
]
for m in mods:
    try:
        mod = __import__(m)
        v = getattr(mod, '__version__', 'installed')
        results.append(f'OK: {m} ({v})')
    except ImportError as e:
        results.append(f'MISSING: {m} -> {e}')

out = '\n'.join(results)
import pathlib
outfile = pathlib.Path(__file__).parent / 'import_check_results.txt'
# Write to a results file so we can read it back
with open(outfile, 'w') as f:
    f.write(out + '\n')

print(out)
sys.stdout.flush()
