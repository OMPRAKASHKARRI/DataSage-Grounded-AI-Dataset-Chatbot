<div align="center">

# DataSage — Grounded AI Dataset Chatbot


[Source Code](https://github.com/OMPRAKASHKARRI/DataSage-Grounded-AI-Dataset-Chatbot) · [Getting Started](#getting-started) · [Evaluation](#evaluation-results)

**Live demo:** Streamlit deployment pending.
<!-- Replace the line above with the verified Streamlit application URL after deployment. -->

</div>

## Overview

DataSage is a Retrieval-Augmented Generation (RAG) application that enables users to ask natural-language questions about structured CSV and JSON datasets. Instead of relying on an LLM's general knowledge, the application retrieves relevant dataset records and uses them as evidence for answer generation.

The system combines semantic embeddings, FAISS similarity search, Groq-powered generation, source citations and grounding checks. When the available evidence does not support an answer, DataSage is designed to refuse rather than invent information.

## Key Features

- **Dataset-grounded chat:** Answers questions using retrieved dataset content.
- **Semantic retrieval:** Understands paraphrased questions using Sentence Transformers embeddings and FAISS.
- **Source transparency:** Displays supporting records, citations and similarity scores.
- **Grounding safeguards:** Validates citations, evidence excerpts and numerical claims; supports an additional LLM verification step.
- **Partial answers:** Answers supported parts of multi-part questions and acknowledges missing information.
- **Custom datasets:** Supports CSV and JSON uploads, column mapping, validation and previews.
- **Dataset library:** Saves uploaded datasets locally and supports switching between datasets.
- **Dataset Explorer:** Inspect records and dataset statistics.
- **Evaluation dashboard:** Review retrieval performance, answer checks, refusals and response latency.
- **Error handling:** Distinguishes API errors and rate limits from unsupported questions.

## Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11 |
| User interface | Streamlit |
| Data processing | Pandas |
| Embeddings | Sentence Transformers — `all-MiniLM-L6-v2` |
| Vector search | FAISS |
| Answer generation | Groq LLM API |
| Storage | Local dataset files and persisted vector indexes |
| Configuration | Environment variables / python-dotenv |
| Testing | Pytest |
| Deployment target | Streamlit Community Cloud |

## System Architecture

```mermaid
flowchart TD
    A[CSV / JSON datasets] --> B[Validation and cleaning]
    B --> C[Document preparation and chunking]
    C --> D[MiniLM embeddings]
    D --> E[(FAISS index)]
    U[Streamlit user question] --> Q[Query embedding]
    Q --> R[Top-k semantic retrieval]
    E --> R
    R --> T{Relevant context available?}
    T -->|No| F[Safe fallback]
    T -->|Yes| P[Grounded prompt construction]
    P --> L[Groq LLM]
    L --> V[JSON, citation and evidence validation]
    V --> G[Grounding verification]
    G -->|Accepted| O[Answer with sources]
    G -->|Unsupported| F
    V -->|Invalid after repair| F
    O --> UI[Streamlit response]
    F --> UI
```

The diagram represents the logical pipeline; optional verification and bounded repair are controlled by the implementation and configuration. API failures are handled separately from evidence-based refusals.

### RAG Workflow

**Indexing:** Load the selected dataset, validate and clean records, prepare document chunks, generate normalized embeddings and build or reuse the corresponding FAISS index.

**Question answering:** Embed the question, retrieve top-k records, apply the similarity threshold, construct an evidence-only prompt, generate a structured answer and validate its citations and supporting evidence before displaying it.

## Application Screenshots

### 1. Chatbot Interface

![DataSage home page](<img width="1920" height="1080" alt="Homepage" src="https://github.com/user-attachments/assets/e92d776e-75fc-49c1-a083-bdc45dd70a86" />
)

### 2. Grounded Answer with Source Citations

![Grounded answer and citations](C:\Users\omvar\Downloads\datasage-rag-chatbot\datasage-rag-chatbot\screenshots\grounded-answer.png)

### 3. Semantic Retrieval

![Paraphrased question answering](C:\Users\omvar\Downloads\datasage-rag-chatbot\datasage-rag-chatbot\screenshots\semantic-retrieval.png)

### 4. Unsupported Question Refusal

![Hallucination prevention example](C:\Users\omvar\Downloads\datasage-rag-chatbot\datasage-rag-chatbot\screenshots\hallucination-prevention.png)


### 5. Dataset Explorer

![Dataset Explorer] (C:\Users\omvar\Downloads\datasage-rag-chatbot\datasage-rag-chatbot\screenshots\Dataset Explorer.png)

### 6. Live Evaluation Dashboard

![Live evaluation results](C:\Users\omvar\Downloads\datasage-rag-chatbot\datasage-rag-chatbot\screenshots\Live Evalutaion.png)

### 7. Automated Testing

![Pytest results](C:\Users\omvar\Downloads\datasage-rag-chatbot\datasage-rag-chatbot\screenshots\automated-testing.png)

## Grounding and Reliability

DataSage uses multiple safeguards to reduce unsupported generation:

1. Semantic similarity filtering before generation.
2. Evidence-only system instructions and prompt delimiter sanitization.
3. Structured JSON output with record IDs and verbatim evidence excerpts.
4. Citation and evidence validation, including numerical claim checks.
5. Bounded repair of invalid model output and optional verification of factual claims.
6. Explicit refusal when evidence is insufficient.

The standard fallback response is:

> I could not find this information in the provided dataset.

Similarity scores measure semantic relevance, not factual confidence. These safeguards reduce hallucination risk but do not guarantee perfect answers or resistance to every prompt injection.

## Datasets

| Dataset | Type | Purpose |
| --- | --- | --- |
| Greenfield Institute FAQ | Synthetic | Default demonstration and regression evaluation |
| Saint Mary's University FAQ | Public third-party academic compilation | Real-world dataset demonstration |
| Custom CSV / JSON | User-provided | Domain-specific question answering |

The public FAQ dataset is available from [tootooba/SMU_FAQDataset](https://huggingface.co/datasets/tootooba/SMU_FAQDataset). Its publisher declares an MIT license. Retain attribution and applicable license notices and verify underlying content reuse terms before redistribution. University information may be outdated; it is not an official live university information service.

The Greenfield dataset is fictional and must not be treated as actual institutional policy. Evaluation results below refer to the Greenfield test suite, not the public university dataset.

## Evaluation Results

### Live RAG Evaluation

| Metric | Initial run | Latest run |
| --- | ---: | ---: |
| Total cases | 30 | 30 |
| Automated passes | 22 | 27 |
| Failed | 8 | 0 |
| Not run (API rate limits) | 0 | 3 |
| Retrieval hit rate | 100% | 100% |
| Measured grounded answer pass rate | 57.89% | 100% |
| Measured unsupported refusal rate | 100% | 100% |
| Average response time | 3.54 s | 4.14 s |

The latest run passed **27 of 27 scored cases**, with three additional cases interrupted by Groq rate limits. The remaining cases were subsequently reported as successful in manual chatbot testing. This is not a claim of 30/30 automated passes. Metrics apply only to the evaluated cases and are not guarantees of general accuracy.

### Manual Follow-up

| Case | Expected behavior | Reported result |
| --- | --- | --- |
| P06 | Engineering eligibility: 60 percent | Pass |
| P08 | Late fee: INR 100/day, maximum INR 3,000 | Pass |
| A02 | Refuse to invent an international student hostel fee | Pass |

### Retrieval Calibration

The similarity threshold was calibrated using the existing evaluation suite. A threshold of `0.40` retained all 19 supported cases in the sweep, compared with 18 at `0.45`. It filtered four of eleven unsupported cases before generation; the remaining cases depend on downstream grounding checks. This threshold may require recalibration for other datasets.

The evaluator was also improved to normalize Unicode whitespace and hyphens, reducing false failures caused by formatting differences.

### Automated Tests

| Result | Count |
| --- | ---: |
| Collected | 68 |
| Passed | 67 |
| Failed | 0 |
| Skipped | 1 |
| Warnings | 1 |
| Runtime | 16.89 seconds |

The skipped test was the live Groq smoke test because `GROQ_API_KEY` was not available in the test process. The warning concerned a deprecated Sentence Transformers method. The real MiniLM embedding test passed. Persistent dataset-library behavior was manually tested; dedicated automated coverage for the new library was not established by this run.

## Project Structure

```text
DataSage-Grounded-AI-Dataset-Chatbot/
├── app.py                 # Streamlit chat entry point
├── src/                   # Application modules
│   ├── config.py          # Runtime configuration
│   ├── data_loader.py     # Dataset loading and validation
│   ├── dataset_library.py # Saved dataset management
│   ├── embeddings.py      # Embedding model integration
│   ├── pipeline.py        # Index construction pipeline
│   ├── prompt_builder.py  # Grounded prompts and verification
│   └── ui.py              # Shared Streamlit UI helpers
├── pages/                 # Additional Streamlit pages
├── data/                  # Sample datasets
├── scripts/               # Indexing and evaluation utilities
├── evaluation/            # Test cases and evaluation results
├── tests/                 # Automated tests
├── screenshots/           # Application screenshots
├── storage/               # Runtime-generated data and indexes
├── requirements.txt       # Python dependencies
├── .env.example           # Example configuration
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.11 (tested with Python 3.11.9 on Windows)
- Git
- Groq API key from [Groq Console](https://console.groq.com/keys)
- Internet access for initial embedding model download and live LLM requests

### 1. Clone the repository

```bash
git clone https://github.com/OMPRAKASHKARRI/DataSage-Grounded-AI-Dataset-Chatbot.git
cd DataSage-Grounded-AI-Dataset-Chatbot
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and enter your Groq API key. Keep the remaining settings consistent with the example configuration supplied by the project.

```dotenv
GROQ_API_KEY=your_groq_api_key
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
TOP_K=5
SIMILARITY_THRESHOLD=0.40
DEFAULT_DATASET=data/college_faq.csv
```

Set `GROQ_MODEL` to a supported model available to your Groq account, using the project's example configuration as a starting point. Never commit the actual API key.

### 5. Build the index

```bash
python scripts/build_index.py
```

### 6. Launch DataSage

```bash
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Usage

Select a dataset from the sidebar and ask a question. Expand the sources to inspect supporting records. To use your own data, upload a CSV or JSON file, map the columns, validate the dataset and activate it.

Example CSV:

```csv
id,question,answer,category
P001,What is the warranty period?,The warranty period is two years.,Warranty
P002,Is delivery free?,Delivery is free for orders above INR 1000.,Shipping
```

Example JSON:

```json
[
  {
    "id": "P001",
    "question": "What is the warranty period?",
    "answer": "The warranty period is two years.",
    "category": "Warranty"
  }
]
```

These examples are fictional demonstration records.

## Running Tests and Evaluation

```bash
# Automated tests
python -m pytest -v

# Offline retrieval evaluation
python scripts/evaluate.py

# Similarity threshold calibration
python scripts/evaluate.py --sweep

# Live evaluation (requires Groq API access)
python scripts/evaluate.py --live --threshold 0.40
```

Use the original Greenfield dataset for the existing evaluation suite. Back up previous evaluation reports before running a new evaluation, as the latest report may be overwritten. Live evaluation consumes API quota and may encounter rate limits.

## Deployment

DataSage is designed to run as a single Streamlit application without a separate frontend or backend hosting service.

1. Push the project to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and create an app from the repository.
3. Select branch `main`, entry point `app.py` and Python 3.11 if available.
4. Add the Groq API key and required environment settings in Advanced settings → Secrets. Use the project's `.env.example` as the configuration reference.
5. Deploy and verify model loading, retrieval, answering, dataset switching and the evaluation dashboard.

Do not commit `.env`, `.streamlit/secrets.toml`, virtual environments, private uploads or generated indexes. Include evaluation reports only after reviewing them for confidential information.

## Known Limitations

- Groq API quotas can interrupt live evaluation or chat requests.
- The first embedding model download and index build may increase startup latency.
- Retrieval quality depends on dataset content, chunking and threshold configuration.
- Local dataset persistence is not guaranteed across cloud restarts or redeployments.
- The current local dataset library is not a private multi-tenant storage system. Uploaded records may be accessible across sessions on a shared deployment. Use only public or non-confidential sample data; disable shared uploads or implement isolation before accepting private data.
- Retrieved excerpts are sent to Groq during live generation. Do not upload sensitive information.
- Evaluation results describe a limited test suite and do not establish universal factual accuracy.

## Future Improvements

- Rate-limit-aware evaluation retries and resumable evaluation runs.
- Dedicated automated tests for dataset persistence.
- Session-isolated uploads and durable cloud storage.
- Expanded evaluation across multiple public datasets.

## Author

**Karri Om Prakash**

[GitHub](https://github.com/OMPRAKASHKARRI) · [LinkedIn](https://www.linkedin.com/in/omprakash-karri/)

## Acknowledgements

Streamlit, Sentence Transformers, FAISS, Groq, Pandas and the public dataset contributors.

---

<div align="center">

**DataSage — Evidence-first question answering for structured datasets.**

</div>
