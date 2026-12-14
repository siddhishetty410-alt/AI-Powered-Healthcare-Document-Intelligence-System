# DocuMind AI – Intelligent Document Processing & Understanding Platform

An AI-powered document intelligence platform that combines OCR, Large Language Models (LLMs), structured information extraction, and Retrieval-Augmented Generation (RAG) to convert unstructured documents into searchable, validated information.

## Overview

DocuMind AI automates document processing through an intelligent pipeline that extracts text from PDF and image files, identifies important information, validates the extracted data, and enables users to ask questions about their documents.

The platform is designed around synthetic healthcare and insurance documents and focuses on extraction accuracy, reliability, evaluation, and human review.

## Key Features

- **Document Upload:** Upload PDF, PNG, and JPG documents.
- **OCR Processing:** Extract text from scanned documents and images.
- **AI-Powered Extraction:** Convert unstructured text into structured JSON using LLMs.
- **Data Validation:** Validate extracted fields using Pydantic.
- **Human-in-the-Loop Review:** Review and correct AI-generated results.
- **Document Management:** Store, search, and retrieve processed documents.
- **RAG-Based Question Answering:** Ask questions about documents and receive answers grounded in retrieved content.
- **Model Comparison:** Compare extraction models and prompts.
- **Evaluation Analytics:** Measure extraction quality using standard evaluation metrics.
- **Interactive Dashboard:** Monitor document processing and evaluation results.

## System Architecture

```mermaid
flowchart TD
    A[Document Upload] --> B[PDF and Image Processing]
    B --> C[OCR Engine]
    C --> D[Extracted Text]
    D --> E[LLM Information Extraction]
    E --> F[Pydantic Validation]
    F --> G[Structured JSON]
    G --> H[Database Storage]
    H --> I[Dashboard and Human Review]
    D --> J[RAG Pipeline]
    J --> K[Document Question Answering]
    G --> L[Evaluation Engine]
    L --> M[Performance Analytics]
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| Frontend | Streamlit |
| OCR | PaddleOCR / Tesseract |
| AI / LLM | Configurable LLM API |
| Data Validation | Pydantic |
| Database | PostgreSQL / SQLite |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS / ChromaDB |
| Retrieval | BM25, Hybrid Retrieval |
| Data Processing | Pandas, NumPy |
| Image Processing | OpenCV, Pillow |
| PDF Processing | PyMuPDF |
| Testing | Pytest |
| Deployment | Docker |

## Information Extraction

The platform is designed to extract structured information from healthcare and insurance documents, including:

- Patient Name
- Date of Birth
- Patient / Member ID
- Diagnosis Code
- Date of Service
- Healthcare Provider
- Insurance Provider
- Claim Amount

Extracted information is returned in structured JSON format.

**Reliability rules:**
- Missing information is represented as `null`.
- Unreadable information is not guessed.
- Extracted values are validated.
- Source evidence is retained where available.
- Human corrections are stored separately from original predictions.

## Evaluation Metrics

DocuMind AI includes an evaluation framework to measure document extraction performance against ground-truth data.

| Metric | Purpose |
|---|---|
| Precision | Measures the correctness of extracted values |
| Recall | Measures how many expected values were extracted |
| F1-score | Balances precision and recall |
| Exact Match | Measures complete document-level matching |
| Missing Field Rate | Measures fields that could not be extracted |
| Processing Latency | Measures processing time |

Evaluation is designed to cover clean, noisy, and incomplete documents.

Actual evaluation results will be reported after running the experiments.

## RAG-Based Document Question Answering

The RAG module enables users to ask questions about uploaded documents.

Processing workflow:

1. Extract document text.
2. Split text into smaller chunks.
3. Generate embeddings.
4. Index document chunks.
5. Retrieve relevant information using vector and keyword search.
6. Generate answers using retrieved context.
7. Display source references.

Retrieval performance can be evaluated using Recall@K and Mean Reciprocal Rank (MRR).

## Project Structure

```text
documind-ai/
│
├── backend/
│   └── app/
│       ├── api/
│       ├── core/
│       ├── database/
│       ├── models/
│       ├── schemas/
│       ├── services/
│       ├── ocr/
│       ├── extraction/
│       ├── validation/
│       ├── evaluation/
│       └── rag/
│
├── frontend/
│   └── app.py
│
├── dataset/
│   ├── documents/
│   ├── ground_truth/
│   └── manifest.json
│
├── experiments/
├── tests/
├── scripts/
├── docs/
│
├── requirements.txt
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/documind-ai.git
cd documind-ai
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows PowerShell**
```powershell
.\venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example`.

Add the required LLM provider credentials and database configuration.

Never commit your `.env` file or API keys.

### 5. Run the backend

```bash
uvicorn backend.app.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Run the frontend

```bash
streamlit run frontend/app.py
```

Use the actual import path and startup commands from the completed implementation if they differ.

## Running Tests

```bash
pytest
```

## Dataset

The project uses synthetic healthcare and insurance documents for development and evaluation.

The dataset is intended to include:
- Different document layouts.
- Clean and noisy scans.
- Rotated and blurred images.
- Incomplete documents.
- Ground-truth JSON annotations.

No real patient records should be used.

## Screenshots

Add screenshots of the following modules after implementation:

- Dashboard
- Document Upload
- OCR Output
- AI Extraction Results
- Human Review
- RAG Question Answering
- Evaluation Analytics
- Model Comparison

## Current Development Status

Update this section as features are implemented and tested.

- [ ] Document upload
- [ ] OCR processing
- [ ] LLM information extraction
- [ ] Structured data validation
- [ ] Database integration
- [ ] Human review
- [ ] Document search
- [ ] Evaluation framework
- [ ] Model comparison
- [ ] RAG question answering
- [ ] Interactive dashboard
- [ ] Automated tests
- [ ] Docker deployment

## Future Enhancements

- Support additional document categories.
- Improve extraction accuracy for complex layouts.
- Add multilingual OCR.
- Introduce confidence-based human review.
- Support batch document processing.
- Improve retrieval and reranking.
- Add authentication and role-based access control.

## Disclaimer

DocuMind AI is an educational and portfolio project. It uses synthetic data and is not intended for clinical diagnosis, insurance claim decisions, or production healthcare workflows.

## Author

**Siddhi Shetty**

GitHub: https://github.com/siddhishetty410-alt

LinkedIn: https://linkedin.com/in/siddhi-shetty-656195294

---

**DocuMind AI – Turning unstructured documents into structured intelligence.**
