"""Direct dataset generator — no importlib."""
import sys, os, pathlib, json, random, re

ROOT = pathlib.Path(r"c:\Users\Siddhi Shetty\OneDrive\cyber projects mini\healthcare-document-ai")
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

# ── inline all the generation logic so there are no import issues ──

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors as rl_colors
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

from PIL import Image, ImageDraw, ImageFilter, ImageFont
import numpy as np

FIRST_NAMES = ["James","Mary","Robert","Patricia","John","Jennifer","Michael","Linda",
               "William","Barbara","David","Susan","Richard","Jessica","Joseph","Karen",
               "Thomas","Sarah","Charles","Lisa","Christopher","Nancy","Daniel","Margaret"]
LAST_NAMES  = ["Smith","Johnson","Williams","Brown","Jones","Garcia","Miller","Davis",
               "Rodriguez","Martinez","Hernandez","Lopez","Gonzalez","Wilson","Anderson",
               "Thomas","Taylor","Moore","Jackson","Martin","Lee","Thompson","White"]
INSURANCE   = ["BlueCross BlueShield Health","United Healthcare Solutions","Aetna Medical Group",
                "Cigna Health Network","Humana Insurance Corp","Kaiser Permanente Plans",
                "Anthem Health Services","Centene Healthcare","Molina Medical Insurance","WellCare Health Plans"]
PROVIDERS   = ["City General Hospital","Metro Health Medical Center","Sunrise Family Clinic",
                "Valley Medical Associates","Riverside Community Hospital","Lakeside Health Center",
                "Greenfield Medical Group","Summit Regional Hospital","Oakwood Family Medicine",
                "Clearview Diagnostic Center","Northside Medical Plaza","Southgate Health Clinic"]
DIAG_CODES  = ["Z00.00","J06.9","M54.5","K21.0","I10","E11.9","J45.909","F32.9",
                "M17.11","N39.0","J02.9","L30.9","G43.909","H66.90","Z12.31"]
DOC_TYPES   = ["patient_registration","medical_claim","billing_statement",
                "insurance_member","service_record","diagnosis_form"]

def make_gt(doc_id, rng):
    fn = rng.choice(FIRST_NAMES); ln = rng.choice(LAST_NAMES)
    yr = rng.randint(1950,2000); mo = rng.randint(1,12); dy = rng.randint(1,28)
    syr = rng.randint(2024,2026); smo = rng.randint(1,12); sdy = rng.randint(1,28)
    return {
        "document_id":    doc_id,
        "patient_name":   f"{fn} {ln}",
        "date_of_birth":  f"{yr}-{mo:02d}-{dy:02d}",
        "member_id":      f"MEM-{rng.randint(10000,99999)}",
        "diagnosis_code": rng.choice(DIAG_CODES),
        "date_of_service":f"{syr}-{smo:02d}-{sdy:02d}",
        "provider_name":  rng.choice(PROVIDERS),
        "insurance_provider": rng.choice(INSURANCE),
        "claim_amount":   round(rng.uniform(150.0, 15000.0), 2),
    }

def make_incomplete(gt, rng):
    gt = dict(gt)
    for f in rng.sample(["diagnosis_code","member_id","claim_amount","date_of_birth","insurance_provider"],
                         k=rng.randint(1,3)):
        gt[f] = None
    return gt

def build_text(gt, doc_type):
    p = gt.get; amt = f"${p('claim_amount'):,.2f}" if p('claim_amount') else "N/A"
    return f"""{doc_type.upper().replace('_',' ')}
{'='*40}

Patient Name:       {p('patient_name') or 'N/A'}
Date of Birth:      {p('date_of_birth') or 'N/A'}
Member ID:          {p('member_id') or 'N/A'}
Insurance Provider: {p('insurance_provider') or 'N/A'}

Date of Service:    {p('date_of_service') or 'N/A'}
Provider Name:      {p('provider_name') or 'N/A'}
Diagnosis Code:     {p('diagnosis_code') or 'N/A'}
Claim Amount:       {amt}

Authorized Signature: _________________________
"""

def make_png(text, path, difficulty, rng):
    w, h = 850, 1100
    img = Image.new("RGB", (w, h), (255,255,255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except:
        font = ImageFont.load_default()
    y = 40
    for line in text.split("\n"):
        draw.text((40, y), line, fill=(30,30,30), font=font)
        y += 22
        if y > h - 50: break
    if difficulty == "noisy":
        arr = np.array(img, dtype=np.float32)
        arr = np.clip(arr + np.random.normal(0, rng.randint(15,40), arr.shape), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3,1.2)))
        img = img.rotate(rng.uniform(-3,3), fillcolor=(255,255,255))
    elif difficulty == "incomplete":
        d2 = ImageDraw.Draw(img)
        for _ in range(rng.randint(1,3)):
            x1 = rng.randint(0, w//2); y1 = rng.randint(h//4, h*3//4)
            d2.rectangle([x1,y1,x1+rng.randint(80,200),y1+rng.randint(15,25)], fill=(240,240,240))
    img.save(str(path), "PNG", dpi=(150,150))

def make_pdf(gt, doc_type, path):
    if not HAS_REPORTLAB:
        return False
    try:
        doc = SimpleDocTemplate(str(path), pagesize=A4,
                                rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=72)
        styles = getSampleStyleSheet()
        story = [Paragraph(doc_type.upper().replace("_"," "), styles["Heading1"]), Spacer(1,0.2*inch)]
        p = gt.get
        data = [
            ["Patient Name:", p("patient_name") or "N/A"],
            ["Date of Birth:", p("date_of_birth") or "N/A"],
            ["Member ID:", p("member_id") or "N/A"],
            ["Insurance Provider:", p("insurance_provider") or "N/A"],
            ["Date of Service:", p("date_of_service") or "N/A"],
            ["Provider Name:", p("provider_name") or "N/A"],
            ["Diagnosis Code:", p("diagnosis_code") or "N/A"],
            ["Claim Amount:", f"${p('claim_amount'):,.2f}" if p("claim_amount") else "N/A"],
        ]
        tbl = Table(data, colWidths=[2.2*inch, 3.8*inch])
        tbl.setStyle(TableStyle([
            ("FONTSIZE",(0,0),(-1,-1),11),
            ("GRID",(0,0),(-1,-1),0.5,rl_colors.grey),
            ("BACKGROUND",(0,0),(0,-1),rl_colors.lightgrey),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
            ("TOPPADDING",(0,0),(-1,-1),5),
            ("BOTTOMPADDING",(0,0),(-1,-1),5),
        ]))
        story.append(tbl)
        doc.build(story)
        return True
    except Exception as e:
        print(f"  PDF failed: {e}")
        return False

# ── Main generation ──
COUNT = 100
SEED  = 42
rng   = random.Random(SEED)
np.random.seed(SEED)

docs_dir = ROOT / "dataset" / "documents"
gt_dir   = ROOT / "dataset" / "ground_truth"
docs_dir.mkdir(parents=True, exist_ok=True)
gt_dir.mkdir(parents=True, exist_ok=True)

DIFF_LABELS  = ["clean","noisy","incomplete","complex"]
DIFF_WEIGHTS = [0.40, 0.30, 0.20, 0.10]

manifest = []
for i in range(1, COUNT+1):
    doc_id = f"document_{i:03d}"
    diff   = rng.choices(DIFF_LABELS, weights=DIFF_WEIGHTS, k=1)[0]
    dtype  = rng.choice(DOC_TYPES)

    gt = make_gt(doc_id, rng)
    if diff == "incomplete":
        gt = make_incomplete(gt, rng)

    # Try PDF first, fall back to PNG
    fmt = "png"
    if HAS_REPORTLAB and rng.random() < 0.7:
        pdf_path = docs_dir / f"{doc_id}.pdf"
        if make_pdf(gt, dtype, pdf_path):
            fmt = "pdf"
        else:
            png_path = docs_dir / f"{doc_id}.png"
            make_png(build_text(gt, dtype), png_path, diff, rng)
    else:
        png_path = docs_dir / f"{doc_id}.png"
        make_png(build_text(gt, dtype), png_path, diff, rng)

    # Save ground truth
    with open(gt_dir / f"{doc_id}.json", "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=2)

    manifest.append({
        "document_id": doc_id,
        "format": fmt,
        "document_type": dtype,
        "difficulty_level": diff,
        "has_ground_truth": True,
        "ground_truth_file": f"ground_truth/{doc_id}.json",
    })

    if i % 20 == 0:
        print(f"  Generated {i}/{COUNT}...")

# Save manifest
with open(ROOT / "dataset" / "manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

# Verify
all_ok = True
for entry in manifest:
    p = gt_dir / f"{entry['document_id']}.json"
    if not p.exists():
        print(f"  MISSING: {entry['document_id']}")
        all_ok = False

diffs = {}
for e in manifest:
    d = e["difficulty_level"]
    diffs[d] = diffs.get(d, 0) + 1

fmts = {}
for e in manifest:
    fm = e["format"]
    fmts[fm] = fmts.get(fm, 0) + 1

result_lines = [
    f"Generated: {len(manifest)} documents",
    f"Verified:  {all_ok}",
    f"Difficulty distribution: {diffs}",
    f"Format distribution:     {fmts}",
]
result_text = "\n".join(result_lines)

out_path = ROOT / "dataset_gen_results.txt"
out_path.write_text(result_text + "\n", encoding="utf-8")
print(result_text)
