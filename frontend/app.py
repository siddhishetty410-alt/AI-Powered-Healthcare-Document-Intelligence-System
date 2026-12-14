"""
DocuMind AI — Streamlit Dashboard
------------------------------------
10-section professional dashboard for the AI Document Intelligence Platform.

Sections:
  1. Overview
  2. Upload Document
  3. OCR Results
  4. AI Extraction
  5. Human Review
  6. Document History
  7. Search Documents
  8. RAG Chat
  9. Model Comparison
 10. Evaluation Analytics

Run with: streamlit run frontend/app.py
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
import streamlit as st

# ── Settings ──────────────────────────────────────────────────────
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
/* Page background */
.main { background-color: #f8fafc; }

/* Metric cards */
.metric-card {
    background: white;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    border-left: 4px solid #3b82f6;
    margin-bottom: 12px;
}
.metric-value { font-size: 2rem; font-weight: 700; color: #1e40af; }
.metric-label { font-size: 0.85rem; color: #6b7280; margin-top: 4px; }

/* Status badges */
.badge-green  { background:#d1fae5; color:#065f46; padding:3px 10px; border-radius:20px; font-size:0.8rem; font-weight:600; }
.badge-yellow { background:#fef3c7; color:#92400e; padding:3px 10px; border-radius:20px; font-size:0.8rem; font-weight:600; }
.badge-red    { background:#fee2e2; color:#991b1b; padding:3px 10px; border-radius:20px; font-size:0.8rem; font-weight:600; }
.badge-blue   { background:#dbeafe; color:#1e40af; padding:3px 10px; border-radius:20px; font-size:0.8rem; font-weight:600; }

/* Section headers */
.section-header {
    font-size: 1.5rem; font-weight: 700; color: #111827;
    border-bottom: 2px solid #e5e7eb; padding-bottom: 8px; margin-bottom: 20px;
}

/* JSON viewer */
.json-block {
    background: #1e293b; color: #e2e8f0;
    padding: 16px; border-radius: 8px;
    font-family: monospace; font-size: 0.85rem;
    white-space: pre-wrap; overflow-x: auto;
}

/* Sidebar */
section[data-testid="stSidebar"] { background: #1e293b !important; }
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] .stRadio label { color: #e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)


# ── API helpers ───────────────────────────────────────────────────

def api_get(path: str, params: dict = None) -> dict | None:
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=15)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot connect to backend. Start it with: `uvicorn backend.main:app --reload`")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_post(path: str, json_data: dict = None, files: dict = None) -> dict | None:
    try:
        if files:
            r = requests.post(f"{API_BASE}{path}", files=files, timeout=30)
        else:
            r = requests.post(f"{API_BASE}{path}", json=json_data, timeout=60)
        if r.status_code in (200, 201):
            return r.json()
        st.error(f"API error {r.status_code}: {r.json().get('detail', r.text)}")
        return None
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot connect to backend. Start it with: `uvicorn backend.main:app --reload`")
        return None
    except Exception as e:
        st.error(f"Request failed: {e}")
        return None


def status_badge(status: str) -> str:
    s = str(status).lower()
    if s in ("reviewed", "validated"):
        return f'<span class="badge-green">{status}</span>'
    elif s in ("extracted", "ocr_complete"):
        return f'<span class="badge-blue">{status}</span>'
    elif s in ("review_pending", "uploaded"):
        return f'<span class="badge-yellow">{status}</span>'
    else:
        return f'<span class="badge-red">{status}</span>'


def fmt_null(v):
    if v is None:
        return "—"
    return str(v)


# ── Sidebar navigation ────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🏥 DocuMind AI")
    st.markdown("*AI Document Intelligence*")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        [
            "📊 Overview",
            "📤 Upload Document",
            "🔍 OCR Results",
            "🤖 AI Extraction",
            "✏️ Human Review",
            "📁 Document History",
            "🔎 Search Documents",
            "💬 RAG Chat",
            "⚖️ Model Comparison",
            "📈 Evaluation Analytics",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    health = api_get("/health")
    if health:
        st.markdown(f"**Status:** 🟢 Online")
        st.markdown(f"**OCR:** `{health.get('ocr_engine','?')}`")
        st.markdown(f"**LLM:** `{'configured' if health.get('llm_configured') else 'mock'}`")
    else:
        st.markdown("**Status:** 🔴 Offline")


# ═══════════════════════════════════════════════════════════════════
#  1. OVERVIEW
# ═══════════════════════════════════════════════════════════════════

if page == "📊 Overview":
    st.markdown('<div class="section-header">📊 Overview Dashboard</div>', unsafe_allow_html=True)

    docs_data = api_get("/api/documents", {"page": 1, "page_size": 100})
    eval_data = api_get("/api/evaluation")

    total = 0
    processed = 0
    pending_review = 0
    reviewed = 0

    if docs_data:
        total = docs_data.get("total", 0)
        docs_list = docs_data.get("documents", [])
        processed = sum(1 for d in docs_list if d["status"] in ("extracted", "validated", "reviewed"))
        pending_review = sum(1 for d in docs_list if d["status"] == "review_pending")
        reviewed = sum(1 for d in docs_list if d["status"] == "reviewed")

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📄 Total Documents", total)
    with col2:
        st.metric("✅ Processed", processed)
    with col3:
        st.metric("⏳ Pending Review", pending_review)
    with col4:
        st.metric("✔️ Reviewed", reviewed)

    st.markdown("---")

    # Latest evaluation summary
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("#### Document Processing Status")
        if docs_data and docs_data.get("documents"):
            status_counts = {}
            for d in docs_data["documents"]:
                s = d["status"]
                status_counts[s] = status_counts.get(s, 0) + 1
            if status_counts:
                fig = px.pie(
                    values=list(status_counts.values()),
                    names=list(status_counts.keys()),
                    color_discrete_sequence=px.colors.qualitative.Set3,
                    hole=0.4,
                )
                fig.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=280)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No documents processed yet.")
        else:
            st.info("Upload documents to see processing statistics.")

    with col_right:
        st.markdown("#### Latest Evaluation")
        if eval_data and eval_data.get("experiments"):
            exp = eval_data["experiments"][0]
            f1 = exp.get("overall_f1")
            prec = exp.get("overall_precision")
            rec = exp.get("overall_recall")
            exact = exp.get("exact_document_match_rate")

            st.metric("F1 Score", f"{f1:.3f}" if f1 is not None else "N/A")
            st.metric("Precision", f"{prec:.3f}" if prec is not None else "N/A")
            st.metric("Recall", f"{rec:.3f}" if rec is not None else "N/A")
            st.metric("Exact Match", f"{exact:.1%}" if exact is not None else "N/A")
            st.caption(f"Experiment: {exp.get('experiment_name','?')}")
        else:
            st.info("Run an evaluation to see metrics here.")

    # Recent documents table
    st.markdown("#### Recent Documents")
    if docs_data and docs_data.get("documents"):
        rows = []
        for d in docs_data["documents"][:10]:
            rows.append({
                "ID": d["document_id"][:8] + "...",
                "File": d["original_filename"],
                "Type": d["file_type"].upper(),
                "Status": d["status"],
                "Extracted": "✅" if d.get("has_extraction") else "—",
                "Reviewed": "✅" if d.get("has_review") else "—",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No documents uploaded yet. Go to **Upload Document** to get started.")


# ═══════════════════════════════════════════════════════════════════
#  2. UPLOAD DOCUMENT
# ═══════════════════════════════════════════════════════════════════

elif page == "📤 Upload Document":
    st.markdown('<div class="section-header">📤 Upload Document</div>', unsafe_allow_html=True)

    st.markdown("""
    Upload a healthcare or insurance document for processing.
    Supported formats: **PDF**, **PNG**, **JPG/JPEG** (max 50 MB)
    """)

    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "png", "jpg", "jpeg"],
        help="Upload a healthcare claim form, billing statement, or insurance document.",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        auto_extract = st.checkbox("Auto-extract after upload", value=True,
                                   help="Automatically run OCR and AI extraction after upload")
    with col2:
        prompt_ver = st.selectbox("Extraction prompt", ["v2 (with evidence)", "v1 (simple)"],
                                   help="v2 includes source evidence for each extracted field")

    prompt_map = {"v2 (with evidence)": "v2", "v1 (simple)": "v1"}

    if uploaded_file:
        st.markdown("---")
        col_prev, col_info = st.columns([1, 1])

        with col_prev:
            st.markdown("**Preview**")
            if uploaded_file.type == "application/pdf":
                st.info("PDF preview not shown — will be processed by OCR engine.")
            else:
                st.image(uploaded_file, use_container_width=True, caption=uploaded_file.name)

        with col_info:
            st.markdown("**File Information**")
            st.write(f"• **Name:** {uploaded_file.name}")
            st.write(f"• **Type:** {uploaded_file.type}")
            st.write(f"• **Size:** {uploaded_file.size / 1024:.1f} KB")

        if st.button("🚀 Upload & Process", type="primary", use_container_width=True):
            # Upload
            with st.spinner("Uploading document..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                upload_result = api_post("/api/upload-document", files=files)

            if upload_result:
                doc_id = upload_result["document_id"]
                st.success(f"✅ Uploaded! Document ID: `{doc_id}`")
                st.session_state["last_doc_id"] = doc_id

                if auto_extract:
                    with st.spinner("Running OCR and AI extraction..."):
                        extract_result = api_post("/api/extract", json_data={
                            "document_id": doc_id,
                            "prompt_version": prompt_map[prompt_ver],
                        })

                    if extract_result:
                        fields = extract_result.get("extracted_fields", {})
                        st.success("✅ Extraction complete!")

                        st.markdown("**Extracted Fields**")
                        field_names = [
                            "patient_name", "date_of_birth", "member_id", "diagnosis_code",
                            "date_of_service", "provider_name", "insurance_provider", "claim_amount"
                        ]
                        rows = []
                        for fn in field_names:
                            val = fields.get(fn)
                            rows.append({
                                "Field": fn.replace("_", " ").title(),
                                "Value": str(val) if val is not None else "—",
                                "Status": "✅" if val is not None else "⚠️ Missing",
                            })
                        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                        val_passed = extract_result.get("validation_passed", False)
                        if val_passed:
                            st.success("✅ Validation passed")
                        else:
                            errs = extract_result.get("validation_errors", [])
                            st.warning(f"⚠️ Validation issues: {', '.join(errs)}")

                        timing = extract_result.get("total_time_seconds")
                        if timing:
                            st.caption(f"⏱ Total processing time: {timing:.2f}s")

                        st.info(f"📋 Go to **Human Review** to correct any errors | Document ID: `{doc_id}`")


# ═══════════════════════════════════════════════════════════════════
#  3. OCR RESULTS
# ═══════════════════════════════════════════════════════════════════

elif page == "🔍 OCR Results":
    st.markdown('<div class="section-header">🔍 OCR Results</div>', unsafe_allow_html=True)

    doc_id = st.text_input("Document ID", value=st.session_state.get("last_doc_id", ""),
                            placeholder="Paste a document ID...")

    if doc_id:
        data = api_get(f"/api/documents/{doc_id}")
        if data:
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown("**Document Info**")
                st.write(f"**File:** {data.get('original_filename')}")
                st.write(f"**Type:** {data.get('file_type','?').upper()}")
                st.write(f"**Pages:** {data.get('ocr_page_count', '—')}")
                st.write(f"**OCR Engine:** {data.get('ocr_engine', '—')}")
                ocr_time = data.get("ocr_processing_time_seconds")
                st.write(f"**OCR Time:** {f'{ocr_time:.2f}s' if ocr_time else '—'}")
                st.markdown(status_badge(data.get("status", "unknown")), unsafe_allow_html=True)

            with col2:
                ocr_error = data.get("ocr_error")
                if ocr_error:
                    st.error(f"OCR Error: {ocr_error}")
                ocr_text = data.get("ocr_text")
                if ocr_text:
                    st.markdown("**Extracted Text**")
                    st.text_area("OCR Output", value=ocr_text, height=400,
                                  label_visibility="collapsed")
                    st.caption(f"Character count: {len(ocr_text):,}")
                else:
                    st.info("No OCR text available. Upload and extract a document first.")
    else:
        st.info("Enter a document ID to view OCR results.")


# ═══════════════════════════════════════════════════════════════════
#  4. AI EXTRACTION
# ═══════════════════════════════════════════════════════════════════

elif page == "🤖 AI Extraction":
    st.markdown('<div class="section-header">🤖 AI Extraction Results</div>', unsafe_allow_html=True)

    doc_id = st.text_input("Document ID", value=st.session_state.get("last_doc_id", ""),
                            placeholder="Paste a document ID...")

    if doc_id:
        data = api_get(f"/api/documents/{doc_id}")
        if data:
            extracted = data.get("extracted_fields")

            col1, col2 = st.columns([3, 2])
            with col1:
                st.markdown("**Extracted Fields**")
                if extracted:
                    field_labels = {
                        "patient_name": "Patient Name",
                        "date_of_birth": "Date of Birth",
                        "member_id": "Member ID",
                        "diagnosis_code": "Diagnosis Code",
                        "date_of_service": "Date of Service",
                        "provider_name": "Provider Name",
                        "insurance_provider": "Insurance Provider",
                        "claim_amount": "Claim Amount",
                    }
                    rows = []
                    for key, label in field_labels.items():
                        val = extracted.get(key)
                        rows.append({
                            "Field": label,
                            "Extracted Value": str(val) if val is not None else "—",
                            "Status": "✅ Extracted" if val is not None else "⚠️ Missing",
                        })
                    df = pd.DataFrame(rows)
                    st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.info("No extraction data. Run extraction first.")

            with col2:
                st.markdown("**Extraction Metadata**")
                st.write(f"**Model:** {data.get('extraction_model', '—')}")
                st.write(f"**Prompt:** {data.get('extraction_prompt_version', '—')}")
                ext_time = data.get("extraction_processing_time_seconds")
                st.write(f"**LLM Time:** {f'{ext_time:.2f}s' if ext_time else '—'}")
                in_tok = data.get("extraction_input_tokens")
                out_tok = data.get("extraction_output_tokens")
                st.write(f"**Tokens In/Out:** {in_tok or '—'} / {out_tok or '—'}")

                val_passed = data.get("validation_passed")
                if val_passed is True:
                    st.success("✅ Validation passed")
                elif val_passed is False:
                    st.warning("⚠️ Validation issues")
                    for err in (data.get("validation_errors") or []):
                        st.caption(f"• {err}")

            st.markdown("**Raw JSON Output**")
            if extracted:
                st.code(json.dumps(extracted, indent=2), language="json")
            else:
                st.info("No JSON available.")


# ═══════════════════════════════════════════════════════════════════
#  5. HUMAN REVIEW
# ═══════════════════════════════════════════════════════════════════

elif page == "✏️ Human Review":
    st.markdown('<div class="section-header">✏️ Human Review</div>', unsafe_allow_html=True)

    st.markdown("Review and correct AI-extracted fields. The original prediction is preserved.")

    doc_id = st.text_input("Document ID", value=st.session_state.get("last_doc_id", ""),
                            placeholder="Paste a document ID...")

    if doc_id:
        data = api_get(f"/api/documents/{doc_id}")
        if data and data.get("extracted_fields"):
            extracted = data["extracted_fields"]

            st.markdown("---")
            st.markdown("**Edit Fields** *(leave blank to keep value, clear to set null)*")

            with st.form("review_form"):
                col1, col2 = st.columns(2)
                with col1:
                    patient_name = st.text_input("Patient Name", value=extracted.get("patient_name") or "")
                    date_of_birth = st.text_input("Date of Birth (YYYY-MM-DD)", value=extracted.get("date_of_birth") or "")
                    member_id = st.text_input("Member ID", value=extracted.get("member_id") or "")
                    diagnosis_code = st.text_input("Diagnosis Code", value=extracted.get("diagnosis_code") or "")
                with col2:
                    date_of_service = st.text_input("Date of Service (YYYY-MM-DD)", value=extracted.get("date_of_service") or "")
                    provider_name = st.text_input("Provider Name", value=extracted.get("provider_name") or "")
                    insurance_provider = st.text_input("Insurance Provider", value=extracted.get("insurance_provider") or "")
                    claim_amount = st.text_input("Claim Amount", value=str(extracted.get("claim_amount") or ""))

                reviewer_notes = st.text_area("Reviewer Notes (optional)")
                is_approved = st.checkbox("✅ Mark as approved")

                submitted = st.form_submit_button("💾 Save Review", type="primary")

            if submitted:
                # Parse claim amount
                try:
                    amt = float(claim_amount) if claim_amount.strip() else None
                except ValueError:
                    amt = None

                payload = {
                    "corrected_fields": {
                        "patient_name": patient_name or None,
                        "date_of_birth": date_of_birth or None,
                        "member_id": member_id or None,
                        "diagnosis_code": diagnosis_code or None,
                        "date_of_service": date_of_service or None,
                        "provider_name": provider_name or None,
                        "insurance_provider": insurance_provider or None,
                        "claim_amount": amt,
                    },
                    "reviewer_notes": reviewer_notes or None,
                    "is_approved": is_approved,
                }
                result = api_post(f"/api/review/{doc_id}", json_data=payload)
                if result:
                    st.success(f"✅ {result['message']}")
                    if result.get("changed_fields"):
                        st.info(f"Changed fields: {', '.join(result['changed_fields'])}")

            # Show existing review
            if data.get("has_review") and data.get("review_summary"):
                st.markdown("---")
                st.markdown("**Existing Review**")
                rev = data["review_summary"]
                st.write(f"• **Approved:** {'Yes ✅' if rev.get('is_approved') else 'No'}")
                st.write(f"• **Reviewed at:** {rev.get('reviewed_at', '—')}")
                if rev.get("reviewer_notes"):
                    st.write(f"• **Notes:** {rev['reviewer_notes']}")
        else:
            st.info("No extraction data for this document. Upload and extract first.")
    else:
        st.info("Enter a document ID to review.")


# ═══════════════════════════════════════════════════════════════════
#  6. DOCUMENT HISTORY
# ═══════════════════════════════════════════════════════════════════

elif page == "📁 Document History":
    st.markdown('<div class="section-header">📁 Document History</div>', unsafe_allow_html=True)

    col_filter, col_page = st.columns([2, 1])
    with col_filter:
        status_filter = st.selectbox(
            "Filter by status",
            ["All", "uploaded", "ocr_complete", "extracted", "validated", "review_pending", "reviewed"],
        )
    with col_page:
        page_size = st.selectbox("Per page", [10, 20, 50], index=1)

    params = {"page": 1, "page_size": page_size}
    if status_filter != "All":
        params["status"] = status_filter

    data = api_get("/api/documents", params)

    if data:
        total = data.get("total", 0)
        docs = data.get("documents", [])
        st.caption(f"Showing {len(docs)} of {total} documents")

        if docs:
            rows = []
            for d in docs:
                rows.append({
                    "Document ID": d["document_id"][:12] + "...",
                    "Full ID": d["document_id"],
                    "Filename": d["original_filename"],
                    "Type": d["file_type"].upper(),
                    "Status": d["status"],
                    "Extracted": "✅" if d.get("has_extraction") else "—",
                    "Reviewed": "✅" if d.get("has_review") else "—",
                    "Created": str(d.get("created_at", ""))[:19],
                })
            df = pd.DataFrame(rows)

            selected_rows = st.dataframe(
                df[["Document ID", "Filename", "Type", "Status", "Extracted", "Reviewed", "Created"]],
                use_container_width=True, hide_index=True
            )

            # Quick actions
            st.markdown("**Quick Actions**")
            selected_id = st.text_input("Enter Document ID to view details:")
            if selected_id:
                st.session_state["last_doc_id"] = selected_id
                detail = api_get(f"/api/documents/{selected_id}")
                if detail:
                    with st.expander("📄 Document Details", expanded=True):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write(f"**File:** {detail.get('original_filename')}")
                            st.write(f"**Size:** {(detail.get('file_size_bytes',0) or 0) // 1024} KB")
                            st.write(f"**OCR Engine:** {detail.get('ocr_engine','—')}")
                        with col2:
                            st.write(f"**Model:** {detail.get('extraction_model','—')}")
                            st.write(f"**Validation:** {'✅' if detail.get('validation_passed') else '⚠️'}")
                        if detail.get("extracted_fields"):
                            st.json(detail["extracted_fields"])
        else:
            st.info("No documents match the selected filter.")
    else:
        st.info("No documents found. Upload your first document.")


# ═══════════════════════════════════════════════════════════════════
#  7. SEARCH DOCUMENTS
# ═══════════════════════════════════════════════════════════════════

elif page == "🔎 Search Documents":
    st.markdown('<div class="section-header">🔎 Search Documents</div>', unsafe_allow_html=True)

    query = st.text_input(
        "Search",
        placeholder="Search by patient name, member ID, provider, diagnosis code...",
        help="Searches across OCR text and extracted fields"
    )

    if query and len(query) >= 2:
        with st.spinner("Searching..."):
            results = api_get("/api/search", {"query": query})

        if results:
            total = results.get("total", 0)
            st.markdown(f"**{total} result(s) found for:** `{query}`")

            if results.get("results"):
                rows = []
                for r in results["results"]:
                    rows.append({
                        "Document ID": r["document_id"][:12] + "...",
                        "Filename": r["filename"],
                        "Status": r["status"],
                        "Created": str(r.get("created_at", ""))[:19],
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                st.markdown("**Open a result:**")
                for r in results["results"][:5]:
                    if st.button(f"📄 {r['filename']} — {r['document_id'][:8]}..."):
                        st.session_state["last_doc_id"] = r["document_id"]
                        st.info(f"Document ID copied to session. Navigate to **OCR Results** or **AI Extraction**.")
            else:
                st.info("No documents match your search.")
    elif query:
        st.caption("Enter at least 2 characters to search.")
    else:
        st.info("Enter a search term above. You can search by member ID (e.g., `MEM-12345`), patient name, diagnosis code, or provider name.")


# ═══════════════════════════════════════════════════════════════════
#  8. RAG CHAT
# ═══════════════════════════════════════════════════════════════════

elif page == "💬 RAG Chat":
    st.markdown('<div class="section-header">💬 RAG Document Q&A</div>', unsafe_allow_html=True)

    st.markdown("""
    Ask questions about uploaded documents. The system retrieves relevant passages
    and generates a grounded answer. If the answer cannot be found, it will say so explicitly.
    """)

    # RAG index status
    rag_status = api_get("/api/rag/status")
    if rag_status:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Index Built", "✅ Yes" if rag_status.get("is_built") else "❌ No")
        with col2:
            st.metric("Documents Indexed", rag_status.get("document_count", 0))
        with col3:
            st.metric("Text Chunks", rag_status.get("chunk_count", 0))
        if not rag_status.get("is_built"):
            st.info("Index not built yet. Upload and extract documents first to populate the RAG index.")

    st.markdown("---")

    # Chat interface
    if "rag_history" not in st.session_state:
        st.session_state["rag_history"] = []

    col_q, col_opts = st.columns([3, 1])
    with col_q:
        question = st.text_input(
            "Your question",
            placeholder="e.g. What is the diagnosis code for the latest claim?",
        )
    with col_opts:
        retrieval_method = st.selectbox("Retrieval", ["hybrid", "vector", "bm25"])
        top_k = st.slider("Top K chunks", 1, 10, 5)

    if st.button("🔍 Ask", type="primary") and question:
        with st.spinner("Retrieving and generating answer..."):
            result = api_post("/api/rag/query", json_data={
                "question": question,
                "top_k": top_k,
                "retrieval_method": retrieval_method,
            })

        if result:
            st.session_state["rag_history"].append({
                "question": question,
                "answer": result.get("answer"),
                "supported": result.get("answer_supported"),
                "chunks": result.get("retrieved_chunks", []),
                "method": result.get("retrieval_method_used"),
                "warning": result.get("warning"),
            })

    # Display conversation history
    for entry in reversed(st.session_state["rag_history"]):
        with st.container():
            st.markdown(f"**❓ {entry['question']}**")

            if entry.get("warning") and not entry.get("supported"):
                st.warning(f"⚠️ {entry['answer']}")
            elif entry.get("supported"):
                st.success(f"💡 {entry['answer']}")
            else:
                st.info(f"ℹ️ {entry['answer']}")

            if entry.get("chunks"):
                with st.expander(f"📚 Retrieved Sources ({len(entry['chunks'])} chunks, method: {entry.get('method')})"):
                    for i, chunk in enumerate(entry["chunks"], 1):
                        st.markdown(f"**Source {i}:** `{chunk.get('source_filename','?')}` — Page {chunk.get('page_number','?')}")
                        st.text(chunk.get("text", "")[:300] + ("..." if len(chunk.get("text","")) > 300 else ""))
                        st.caption(f"Score: {chunk.get('retrieval_score','?')} | Method: {chunk.get('retrieval_method','?')}")
                        if i < len(entry["chunks"]):
                            st.markdown("---")
            st.markdown("---")

    if st.session_state["rag_history"]:
        if st.button("🗑️ Clear Chat History"):
            st.session_state["rag_history"] = []
            st.rerun()


# ═══════════════════════════════════════════════════════════════════
#  9. MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════

elif page == "⚖️ Model Comparison":
    st.markdown('<div class="section-header">⚖️ Model & Prompt Comparison</div>', unsafe_allow_html=True)

    data = api_get("/api/model-comparison")

    if data and data.get("configurations"):
        configs = data["configurations"]

        st.markdown(f"*{data.get('comparison_notes','')}*")
        st.markdown("---")

        # Comparison table
        rows = []
        for c in configs:
            def fmt(v, pct=False):
                if v is None: return "—"
                return f"{v:.1%}" if pct else f"{v:.4f}"
            rows.append({
                "Configuration": c["configuration_name"],
                "Model": c.get("llm_model", "—"),
                "Prompt": c.get("prompt_version", "—"),
                "Precision": fmt(c.get("overall_precision")),
                "Recall": fmt(c.get("overall_recall")),
                "F1 Score": fmt(c.get("overall_f1")),
                "Exact Match": fmt(c.get("exact_document_match_rate"), pct=True),
                "Avg Latency (s)": f"{c.get('avg_latency_seconds', 0):.2f}" if c.get("avg_latency_seconds") else "—",
                "Cost/Doc": f"${c.get('cost_per_document_usd',0):.4f}" if c.get("cost_per_document_usd") else "—",
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # F1 comparison chart
        if len(configs) > 1:
            st.markdown("#### F1 Score Comparison")
            f1_vals = [c.get("overall_f1") or 0 for c in configs]
            names   = [c["configuration_name"] for c in configs]
            fig = go.Figure(go.Bar(
                x=names, y=f1_vals,
                marker_color=["#3b82f6", "#10b981", "#f59e0b", "#ef4444"][:len(configs)],
                text=[f"{v:.3f}" for v in f1_vals], textposition="outside",
            ))
            fig.update_layout(yaxis=dict(range=[0,1.1], title="F1 Score"),
                              height=350, margin=dict(t=20,b=20))
            st.plotly_chart(fig, use_container_width=True)

            # Latency chart
            lat_vals = [c.get("avg_latency_seconds") or 0 for c in configs]
            if any(v > 0 for v in lat_vals):
                st.markdown("#### Average Latency (seconds)")
                fig2 = go.Figure(go.Bar(
                    x=names, y=lat_vals,
                    marker_color="#8b5cf6",
                    text=[f"{v:.2f}s" for v in lat_vals], textposition="outside",
                ))
                fig2.update_layout(yaxis_title="Seconds", height=300, margin=dict(t=20,b=20))
                st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No experiments available yet. Run the evaluation pipeline to populate comparison data.")
        st.markdown("""
        **To run an evaluation:**
        1. Generate the synthetic dataset: `python gen_dataset_direct.py`
        2. Run the evaluation pipeline via the backend script
        3. Results will appear here automatically
        """)


# ═══════════════════════════════════════════════════════════════════
#  10. EVALUATION ANALYTICS
# ═══════════════════════════════════════════════════════════════════

elif page == "📈 Evaluation Analytics":
    st.markdown('<div class="section-header">📈 Evaluation Analytics</div>', unsafe_allow_html=True)

    eval_list = api_get("/api/evaluation")

    if not eval_list or not eval_list.get("experiments"):
        st.info("No evaluation experiments yet.")
        st.markdown("""
        **How to run an evaluation:**
        ```python
        # From the project root:
        python -c "
        import sys; sys.path.insert(0, '.')
        from backend.app.database.connection import SessionLocal, create_tables
        from backend.app.evaluation.pipeline import EvaluationPipeline
        create_tables()
        db = SessionLocal()
        pipeline = EvaluationPipeline(db=db)
        exp = pipeline.run('mock-baseline', dataset_subset='all', max_documents=20)
        print('F1:', exp.overall_f1)
        db.close()
        "
        ```
        """)
        st.stop()

    # Select experiment
    experiments = eval_list["experiments"]
    exp_names = {f"{e['experiment_name']} ({e['experiment_id'][:8]})": e["experiment_id"]
                 for e in experiments}
    selected_name = st.selectbox("Select experiment", list(exp_names.keys()))
    exp_id = exp_names[selected_name]

    exp = api_get(f"/api/evaluation/{exp_id}")
    if not exp:
        st.stop()

    # Overall metrics
    st.markdown("#### Overall Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Precision", f"{exp.get('overall_precision', 0):.3f}" if exp.get("overall_precision") is not None else "N/A")
    with col2:
        st.metric("Recall", f"{exp.get('overall_recall', 0):.3f}" if exp.get("overall_recall") is not None else "N/A")
    with col3:
        st.metric("F1 Score", f"{exp.get('overall_f1', 0):.3f}" if exp.get("overall_f1") is not None else "N/A")
    with col4:
        exact = exp.get("exact_document_match_rate")
        st.metric("Exact Match", f"{exact:.1%}" if exact is not None else "N/A")

    col5, col6, col7 = st.columns(3)
    with col5:
        missing = exp.get("missing_field_rate")
        st.metric("Missing Field Rate", f"{missing:.1%}" if missing is not None else "N/A")
    with col6:
        lat = exp.get("avg_total_latency_seconds")
        st.metric("Avg Latency", f"{lat:.2f}s" if lat is not None else "N/A")
    with col7:
        st.metric("Documents", exp.get("document_count", "—"))

    st.markdown("---")

    # Per-field metrics
    field_metrics = exp.get("field_metrics", [])
    if field_metrics:
        st.markdown("#### Per-Field Performance")

        df_rows = []
        for fm in field_metrics:
            df_rows.append({
                "Field": fm["field_name"].replace("_", " ").title(),
                "Precision": f"{fm['precision']:.3f}" if fm.get("precision") is not None else "N/A",
                "Recall":    f"{fm['recall']:.3f}"    if fm.get("recall")    is not None else "N/A",
                "F1 Score":  f"{fm['f1']:.3f}"        if fm.get("f1")        is not None else "N/A",
                "Exact Match %": f"{fm.get('exact_match_rate', 0)*100:.1f}%",
                "TP": fm.get("true_positives", 0),
                "FP": fm.get("false_positives", 0),
                "FN": fm.get("false_negatives", 0),
            })
        st.dataframe(pd.DataFrame(df_rows), use_container_width=True, hide_index=True)

        # F1 bar chart per field
        st.markdown("#### F1 Score by Field")
        f1_data = [(fm["field_name"].replace("_"," ").title(), fm.get("f1") or 0) for fm in field_metrics]
        f1_data.sort(key=lambda x: x[1], reverse=True)
        fig = go.Figure(go.Bar(
            x=[x[0] for x in f1_data],
            y=[x[1] for x in f1_data],
            marker_color=["#10b981" if v >= 0.8 else "#f59e0b" if v >= 0.5 else "#ef4444"
                          for _, v in f1_data],
            text=[f"{v:.3f}" for _, v in f1_data],
            textposition="outside",
        ))
        fig.update_layout(
            yaxis=dict(range=[0, 1.1], title="F1 Score"),
            xaxis_tickangle=-30,
            height=380, margin=dict(t=20, b=80),
        )
        st.plotly_chart(fig, use_container_width=True)

        # TP/FP/FN chart
        st.markdown("#### True Positive / False Positive / False Negative by Field")
        fields  = [fm["field_name"].replace("_"," ").title() for fm in field_metrics]
        tp_vals = [fm.get("true_positives", 0) for fm in field_metrics]
        fp_vals = [fm.get("false_positives", 0) for fm in field_metrics]
        fn_vals = [fm.get("false_negatives", 0) for fm in field_metrics]
        fig2 = go.Figure(data=[
            go.Bar(name="TP", x=fields, y=tp_vals, marker_color="#10b981"),
            go.Bar(name="FP", x=fields, y=fp_vals, marker_color="#ef4444"),
            go.Bar(name="FN", x=fields, y=fn_vals, marker_color="#f59e0b"),
        ])
        fig2.update_layout(barmode="group", height=380, xaxis_tickangle=-30,
                           margin=dict(t=20, b=80))
        st.plotly_chart(fig2, use_container_width=True)

    # Experiment config
    with st.expander("⚙️ Experiment Configuration"):
        st.write(f"**Experiment ID:** {exp.get('experiment_id')}")
        st.write(f"**LLM Model:** {exp.get('llm_model','—')}")
        st.write(f"**OCR Engine:** {exp.get('ocr_engine','—')}")
        st.write(f"**Prompt Version:** {exp.get('prompt_version','—')}")
        st.write(f"**Dataset Subset:** {exp.get('dataset_subset','—')}")
        st.write(f"**Cost Estimate:** {'Yes' if exp.get('cost_is_estimate') else 'Measured'}")
