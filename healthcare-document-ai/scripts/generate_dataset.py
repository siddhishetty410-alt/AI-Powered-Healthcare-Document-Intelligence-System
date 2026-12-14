"""
DocuMind AI — Synthetic Dataset Generator
-------------------------------------------
Generates 100+ synthetic healthcare/insurance documents with:
  - Multiple document templates
  - Clean, noisy, incomplete, and complex variants
  - Matching ground-truth JSON for every document
  - A dataset manifest

Usage:
    python scripts/generate_dataset.py
    python scripts/generate_dataset.py --count 50 --seed 123

Why synthetic data?
  Real healthcare documents contain sensitive patient information.
  Synthetic data lets us test the full pipeline without privacy risks.
  Every name, ID, code, and amount is algorithmically generated fiction.

Requirements:
    pip install reportlab Pillow numpy
"""

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    print("WARNING: reportlab not installed. PDF generation disabled. Install with: pip install reportlab")

# ------------------------------------------------------------------ #
#  Synthetic data pools                                               #
# ------------------------------------------------------------------ #

FIRST_NAMES = [
    "James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael", "Linda",
    "William", "Barbara", "David", "Susan", "Richard", "Jessica", "Joseph", "Karen",
    "Thomas", "Sarah", "Charles", "Lisa", "Christopher", "Nancy", "Daniel", "Margaret",
    "Matthew", "Betty", "Anthony", "Sandra", "Donald", "Ashley",
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
    "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson",
    "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Thompson", "White", "Harris",
    "Sanchez", "Clark", "Lewis", "Robinson", "Walker", "Young",
]

INSURANCE_PROVIDERS = [
    "BlueCross BlueShield Health",
    "United Healthcare Solutions",
    "Aetna Medical Group",
    "Cigna Health Network",
    "Humana Insurance Corp",
    "Kaiser Permanente Plans",
    "Anthem Health Services",
    "Centene Healthcare",
    "Molina Medical Insurance",
    "WellCare Health Plans",
]

HEALTHCARE_PROVIDERS = [
    "City General Hospital",
    "Metro Health Medical Center",
    "Sunrise Family Clinic",
    "Valley Medical Associates",
    "Riverside Community Hospital",
    "Lakeside Health Center",
    "Greenfield Medical Group",
    "Summit Regional Hospital",
    "Oakwood Family Medicine",
    "Clearview Diagnostic Center",
    "Northside Medical Plaza",
    "Southgate Health Clinic",
    "Westview Community Hospital",
    "Eastside Specialty Center",
    "Centerpoint Medical Group",
]

DIAGNOSIS_CODES = [
    "Z00.00",   # Encounter for general adult medical exam
    "J06.9",    # Acute upper respiratory infection
    "M54.5",    # Low back pain
    "K21.0",    # Gastro-esophageal reflux disease
    "I10",      # Essential hypertension
    "E11.9",    # Type 2 diabetes mellitus
    "J45.909",  # Unspecified asthma
    "F32.9",    # Major depressive disorder
    "M17.11",   # Primary osteoarthritis, right knee
    "N39.0",    # Urinary tract infection
    "J02.9",    # Acute pharyngitis
    "L30.9",    # Unspecified dermatitis
    "G43.909",  # Migraine
    "H66.90",   # Otitis media
    "Z12.31",   # Encounter for screening mammogram
]

DOCUMENT_TYPES = [
    "patient_registration",
    "medical_claim",
    "insurance_member",
    "service_record",
    "billing_statement",
    "diagnosis_form",
]


# ------------------------------------------------------------------ #
#  Data generation                                                    #
# ------------------------------------------------------------------ #

@dataclass
class GroundTruth:
    document_id: str
    patient_name: str
    date_of_birth: str
    member_id: str
    diagnosis_code: str
    date_of_service: str
    provider_name: str
    insurance_provider: str
    claim_amount: float


def generate_ground_truth(doc_id: str, rng: random.Random) -> GroundTruth:
    """Generate a realistic synthetic ground truth record."""
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    name = f"{first} {last}"

    year = rng.randint(1950, 2000)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    dob = f"{year}-{month:02d}-{day:02d}"

    svc_year = rng.randint(2024, 2026)
    svc_month = rng.randint(1, 12)
    svc_day = rng.randint(1, 28)
    date_of_service = f"{svc_year}-{svc_month:02d}-{svc_day:02d}"

    member_num = rng.randint(10000, 99999)
    member_id = f"MEM-{member_num}"

    claim_amount = round(rng.uniform(150.0, 15000.0), 2)

    return GroundTruth(
        document_id=doc_id,
        patient_name=name,
        date_of_birth=dob,
        member_id=member_id,
        diagnosis_code=rng.choice(DIAGNOSIS_CODES),
        date_of_service=date_of_service,
        provider_name=rng.choice(HEALTHCARE_PROVIDERS),
        insurance_provider=rng.choice(INSURANCE_PROVIDERS),
        claim_amount=claim_amount,
    )


def make_incomplete(gt: GroundTruth, rng: random.Random) -> dict:
    """
    Create a version of ground truth with some fields removed.
    Simulates documents with missing information.
    """
    d = asdict(gt)
    # Randomly remove 1-3 fields (not document_id)
    removable = ["diagnosis_code", "member_id", "claim_amount", "date_of_birth", "insurance_provider"]
    fields_to_remove = rng.sample(removable, k=rng.randint(1, 3))
    for f in fields_to_remove:
        d[f] = None
    return d


# ------------------------------------------------------------------ #
#  Document text templates                                            #
# ------------------------------------------------------------------ #

def build_document_text(gt: GroundTruth, doc_type: str) -> str:
    """Build realistic document text based on document type."""
    if doc_type == "patient_registration":
        return f"""PATIENT REGISTRATION FORM
=========================

Patient Information
-------------------
Patient Name: {gt.patient_name}
Date of Birth: {gt.date_of_birth}
Member ID: {gt.member_id}

Insurance Information
---------------------
Insurance Provider: {gt.insurance_provider}
Group Number: GRP-{gt.member_id.split('-')[1]}

Provider Information
--------------------
Primary Care Provider: {gt.provider_name}

Registration Date: {gt.date_of_service}
"""
    elif doc_type == "medical_claim":
        return f"""MEDICAL CLAIM FORM
==================

CLAIM INFORMATION
-----------------
Date of Service: {gt.date_of_service}
Diagnosis Code: {gt.diagnosis_code}
Claim Amount: ${gt.claim_amount:,.2f}

PATIENT DETAILS
---------------
Patient Name: {gt.patient_name}
Member ID: {gt.member_id}
Date of Birth: {gt.date_of_birth}

SERVICE PROVIDER
----------------
Provider Name: {gt.provider_name}
Insurance Provider: {gt.insurance_provider}

Authorized Signature: _____________________
"""
    elif doc_type == "billing_statement":
        return f"""HEALTHCARE BILLING STATEMENT
=============================

Bill To: {gt.patient_name}
Member ID: {gt.member_id}
Date of Birth: {gt.date_of_birth}

Service Details
---------------
Service Date: {gt.date_of_service}
Rendering Provider: {gt.provider_name}
Diagnosis Code: {gt.diagnosis_code}

Financial Summary
-----------------
Total Charges: ${gt.claim_amount:,.2f}
Insurance Provider: {gt.insurance_provider}
Patient Responsibility: ${round(gt.claim_amount * 0.2, 2):,.2f}
Insurance Payment: ${round(gt.claim_amount * 0.8, 2):,.2f}

Payment Due Date: 30 days from statement date
"""
    else:
        # Generic healthcare service record
        return f"""HEALTHCARE SERVICE RECORD
=========================

Patient: {gt.patient_name}
DOB: {gt.date_of_birth}
Member ID: {gt.member_id}

Visit Information
-----------------
Date of Service: {gt.date_of_service}
Facility: {gt.provider_name}
Diagnosis: {gt.diagnosis_code}
Insurance: {gt.insurance_provider}
Total Claim: ${gt.claim_amount:,.2f}
"""


# ------------------------------------------------------------------ #
#  Image generation                                                   #
# ------------------------------------------------------------------ #

def create_document_image(
    text: str,
    output_path: Path,
    difficulty: str,
    rng: random.Random,
) -> None:
    """
    Create a PNG document image from text.
    Applies degradation based on difficulty level.
    """
    # Create base image
    width, height = 850, 1100
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Try to use a basic font; fall back to default
    try:
        font = ImageFont.truetype("arial.ttf", 14)
        font_title = ImageFont.truetype("arial.ttf", 18)
    except (IOError, OSError):
        font = ImageFont.load_default()
        font_title = font

    # Draw text
    lines = text.split("\n")
    y = 40
    for line in lines:
        if line.strip() and (line.startswith("===") or line.startswith("---")):
            draw.line([(40, y + 8), (width - 40, y + 8)], fill=(180, 180, 180), width=1)
        else:
            is_header = line.strip() and line.strip() == line.upper().strip() and len(line.strip()) > 5
            f = font_title if is_header else font
            draw.text((40, y), line, fill=(30, 30, 30), font=f)
        y += 20
        if y > height - 60:
            break

    # Apply degradation based on difficulty
    if difficulty == "noisy":
        # Add noise
        noise_level = rng.randint(20, 50)
        img_array = np.array(img, dtype=np.float32)
        noise = rng.gauss(0, noise_level) * np.ones_like(img_array)
        noise = np.random.normal(0, noise_level, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)

        # Slight blur
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.5)))

        # Optional slight rotation
        angle = rng.uniform(-3, 3)
        img = img.rotate(angle, fillcolor=(255, 255, 255), expand=False)

    elif difficulty == "incomplete":
        # Partially obscure some regions
        draw2 = ImageDraw.Draw(img)
        for _ in range(rng.randint(1, 3)):
            x1 = rng.randint(0, width // 2)
            y1 = rng.randint(height // 4, height * 3 // 4)
            x2 = x1 + rng.randint(80, 200)
            y2 = y1 + rng.randint(15, 25)
            draw2.rectangle([x1, y1, x2, y2], fill=(240, 240, 240))

    # Save
    img.save(str(output_path), "PNG", dpi=(150, 150))


# ------------------------------------------------------------------ #
#  PDF generation                                                     #
# ------------------------------------------------------------------ #

def create_document_pdf(
    gt: GroundTruth,
    doc_type: str,
    output_path: Path,
    difficulty: str,
) -> None:
    """Create a PDF document using ReportLab."""
    if not REPORTLAB_AVAILABLE:
        return

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=72,
    )
    styles = getSampleStyleSheet()
    story = []

    title_style = styles["Heading1"]
    body_style = styles["BodyText"]

    type_titles = {
        "patient_registration": "PATIENT REGISTRATION FORM",
        "medical_claim": "MEDICAL CLAIM FORM",
        "billing_statement": "HEALTHCARE BILLING STATEMENT",
        "insurance_member": "INSURANCE MEMBER FORM",
        "service_record": "MEDICAL SERVICE RECORD",
        "diagnosis_form": "DIAGNOSIS INFORMATION FORM",
    }

    story.append(Paragraph(type_titles.get(doc_type, "HEALTHCARE DOCUMENT"), title_style))
    story.append(Spacer(1, 0.2 * inch))

    # Patient information table
    data = [
        ["Patient Name:", gt.patient_name or "N/A"],
        ["Date of Birth:", gt.date_of_birth or "N/A"],
        ["Member ID:", gt.member_id or "N/A"],
    ]

    table = Table(data, colWidths=[2 * inch, 4 * inch])
    table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(table)
    story.append(Spacer(1, 0.2 * inch))

    # Service details
    story.append(Paragraph("Service Information", styles["Heading2"]))
    service_data = [
        ["Date of Service:", gt.date_of_service or "N/A"],
        ["Provider Name:", gt.provider_name or "N/A"],
        ["Insurance Provider:", gt.insurance_provider or "N/A"],
        ["Diagnosis Code:", gt.diagnosis_code or "N/A"],
        ["Claim Amount:", f"${gt.claim_amount:,.2f}" if gt.claim_amount else "N/A"],
    ]

    service_table = Table(service_data, colWidths=[2 * inch, 4 * inch])
    service_table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(service_table)
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph("Authorized Signature: _______________________", body_style))

    doc.build(story)


# ------------------------------------------------------------------ #
#  Main generation loop                                               #
# ------------------------------------------------------------------ #

def generate_dataset(
    output_dir: Path,
    count: int = 100,
    seed: int = 42,
) -> list[dict]:
    """
    Generate `count` synthetic documents with ground truth.

    Returns the manifest (list of document metadata dicts).
    """
    rng = random.Random(seed)
    np.random.seed(seed)

    docs_dir = output_dir / "documents"
    gt_dir = output_dir / "ground_truth"
    docs_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    # Difficulty distribution: 40% clean, 30% noisy, 20% incomplete, 10% complex
    difficulty_weights = [0.40, 0.30, 0.20, 0.10]
    difficulty_labels = ["clean", "noisy", "incomplete", "complex"]

    manifest = []
    generated = 0

    for i in range(1, count + 1):
        doc_id = f"document_{i:03d}"
        difficulty = rng.choices(difficulty_labels, weights=difficulty_weights, k=1)[0]
        doc_type = rng.choice(DOCUMENT_TYPES)

        # Generate ground truth
        gt = generate_ground_truth(doc_id, rng)

        # For incomplete documents, null some ground truth fields
        if difficulty == "incomplete":
            gt_dict = make_incomplete(gt, rng)
            # Rebuild gt from modified dict
            gt.diagnosis_code = gt_dict.get("diagnosis_code")
            gt.member_id = gt_dict.get("member_id")
            gt.claim_amount = gt_dict.get("claim_amount")
            gt.date_of_birth = gt_dict.get("date_of_birth")
            gt.insurance_provider = gt_dict.get("insurance_provider")

        # Decide output format: 70% PDF (if available), 30% PNG
        use_pdf = REPORTLAB_AVAILABLE and rng.random() < 0.7

        if use_pdf:
            doc_path = docs_dir / f"{doc_id}.pdf"
            try:
                create_document_pdf(gt, doc_type, doc_path, difficulty)
                file_format = "pdf"
            except Exception as e:
                print(f"  PDF generation failed for {doc_id}: {e}, creating PNG instead")
                doc_path = docs_dir / f"{doc_id}.png"
                text = build_document_text(gt, doc_type)
                create_document_image(text, doc_path, difficulty, rng)
                file_format = "png"
        else:
            doc_path = docs_dir / f"{doc_id}.png"
            text = build_document_text(gt, doc_type)
            create_document_image(text, doc_path, difficulty, rng)
            file_format = "png"

        # Save ground truth JSON
        gt_dict = {
            "document_id": doc_id,
            "patient_name": gt.patient_name,
            "date_of_birth": gt.date_of_birth,
            "member_id": gt.member_id,
            "diagnosis_code": gt.diagnosis_code,
            "date_of_service": gt.date_of_service,
            "provider_name": gt.provider_name,
            "insurance_provider": gt.insurance_provider,
            "claim_amount": gt.claim_amount,
        }

        with open(gt_dir / f"{doc_id}.json", "w", encoding="utf-8") as f:
            json.dump(gt_dict, f, indent=2)

        manifest_entry = {
            "document_id": doc_id,
            "file": str(doc_path.relative_to(output_dir)),
            "format": file_format,
            "document_type": doc_type,
            "difficulty_level": difficulty,
            "has_ground_truth": True,
            "ground_truth_file": f"ground_truth/{doc_id}.json",
        }
        manifest.append(manifest_entry)
        generated += 1

        if i % 10 == 0:
            print(f"  Generated {i}/{count} documents...")

    # Save manifest
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def verify_dataset(output_dir: Path) -> bool:
    """
    Verify that every document in the manifest has a ground-truth file.
    Returns True if all checks pass.
    """
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        print("ERROR: manifest.json not found")
        return False

    with open(manifest_path) as f:
        manifest = json.load(f)

    all_ok = True
    for entry in manifest:
        doc_id = entry["document_id"]
        gt_path = output_dir / "ground_truth" / f"{doc_id}.json"
        if not gt_path.exists():
            print(f"  MISSING ground truth: {doc_id}")
            all_ok = False

    if all_ok:
        print(f"  Verification passed: {len(manifest)} documents, all have ground truth")
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate DocuMind AI synthetic dataset")
    parser.add_argument("--count", type=int, default=100, help="Number of documents to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--output", type=str, default="dataset", help="Output directory")
    args = parser.parse_args()

    output_path = Path(args.output)
    print(f"\nDocuMind AI — Synthetic Dataset Generator")
    print(f"==========================================")
    print(f"Generating {args.count} documents (seed={args.seed})")
    print(f"Output directory: {output_path.resolve()}")
    print(f"ReportLab (PDF): {'Available' if REPORTLAB_AVAILABLE else 'Not installed — PNG only'}")
    print()

    manifest = generate_dataset(output_path, count=args.count, seed=args.seed)

    # Difficulty distribution
    difficulties = {}
    for entry in manifest:
        d = entry["difficulty_level"]
        difficulties[d] = difficulties.get(d, 0) + 1

    formats = {}
    for entry in manifest:
        fmt = entry["format"]
        formats[fmt] = formats.get(fmt, 0) + 1

    print(f"\nGeneration complete!")
    print(f"  Total documents: {len(manifest)}")
    print(f"  Difficulty: {difficulties}")
    print(f"  Formats: {formats}")

    print(f"\nVerifying dataset...")
    ok = verify_dataset(output_path)
    if ok:
        print(f"\nDataset ready at: {output_path.resolve()}")
    else:
        print("\nWARNING: Some documents failed verification")
        sys.exit(1)
