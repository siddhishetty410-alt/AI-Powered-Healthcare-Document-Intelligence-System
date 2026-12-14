import sys, os, pathlib

root = pathlib.Path(r"c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai")
sys.path.insert(0, str(root))
os.chdir(str(root))

from scripts.generate_dataset import generate_dataset, verify_dataset

manifest = generate_dataset(root / "dataset", count=30, seed=42)
ok = verify_dataset(root / "dataset")

result = f"Generated: {len(manifest)}\nVerified: {ok}\n"
outfile = root / "dataset_gen_results.txt"
outfile.write_text(result, encoding="utf-8")
print(result)
