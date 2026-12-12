# DataSage — Grounded AI Dataset Chatbot
*Ask your data. Get evidence-backed answers.*

A Retrieval-Augmented Generation (RAG) chatbot that answers **only** from a supplied CSV/JSON dataset, cites the records it used,
and otherwise replies exactly: **"I could not find this information in the provided dataset."**

Built for the SimplyFI Softech India Pvt. Ltd. assignment. Pure Python (no LangChain): every step is visible and explainable.

> ⚠️ **Honest status:** see [Known limitations](#known-limitations) and `docs/assignment_checklist.md`.
> The default dataset is **synthetic**, live Groq evaluation and screenshots are **pending**, and the real MiniLM model could not be
> downloaded in the build sandbox, so those parts need your local verification.

## Features
- CSV/JSON loading (UTF-8/BOM), validation, whitespace cleanup, duplicate/missing removal, generated IDs, column mapping
- Records → searchable documents, tokenizer-aware chunking with overlap for long text
- `sentence-transformers/all-MiniLM-L6-v2` embeddings (CPU, normalised) → FAISS `IndexFlatIP` (cosine similarity)
- Fingerprinted, persistent index (rebuilds when data/model/chunking changes; datasets never share an index)
- Groq LLM (model set by `GROQ_MODEL`), bounded retries, clear error mapping
- 5-layer grounding: threshold → sufficiency → strict prompt → structured validation → entailment check
- Streamlit UI: chat, sources with similarity scores, cited-vs-retrieved split, dataset upload with column mapping,
  Dataset Explorer, Evaluation page
- 66 offline unit tests + evaluation harness (30 questions) + live-evaluation mode

## Tech stack
Python 3.11 · Streamlit · Pandas · Sentence-Transformers (all-MiniLM-L6-v2) · FAISS-CPU · Groq SDK · python-dotenv · Pydantic · Pytest

## Architecture
```mermaid
flowchart LR
  A[CSV/JSON] --> B[Load + clean] --> C[Documents/chunks] --> D[MiniLM embeddings] --> E[(FAISS index on disk)]
  Q[Question] --> QE[Query embedding] --> S[Top-k search in FAISS] --> T{Above threshold?}
  E -.-> S
  T -- no --> FB[Exact fallback, no LLM call]
  T -- yes --> P[Strict grounded prompt] --> L[Groq LLM] --> G[Validate citations, evidence, numbers] --> V[Entailment check] --> R[Answer + sources]
  G -- invalid after 1 repair --> FB
```
More detail: `docs/architecture.md`.

## Dataset provenance
`data/college_faq.csv` = **112 synthetic records about a fictional college** (Greenfield Institute of Technology). It is *not* a public
dataset. See `data/README.md` for why, candidate public datasets to swap in, and the exact replacement steps.

## Project structure
```
app.py                  Streamlit chat page          src/   core modules (see docs/architecture.md)
pages/                  Dataset Explorer, Evaluation scripts/ build_index.py, evaluate.py, capture_screenshots.py
data/                   dataset + provenance notes   tests/  pytest suite (offline)
evaluation/             30 test cases + results      docs/   architecture, interview guide, checklist
storage/                generated indexes (git-ignored)
```

## Prerequisites
Windows 11, Python 3.11 (3.12 also worked for the non-ML parts), Git, ~1 GB free disk (PyTorch + model), internet for the first
model download, and a free Groq API key from <https://console.groq.com/keys>.

## Setup (Windows PowerShell)
```powershell
cd datasage-rag-chatbot
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env           # then edit .env and set GROQ_API_KEY=...
python scripts/build_index.py         # downloads MiniLM on first run (~90 MB), builds storage/<fingerprint>/
streamlit run app.py
```
Open <http://localhost:8501>. You can also paste the API key in the sidebar (kept in memory only, never saved or logged).

### Configuration (`.env`)
| variable | default | notes |
|---|---|---|
| `GROQ_API_KEY` | – | required for answers |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | **configurable.** Groq retired `llama-3.3-70b-versatile` for free/developer tiers on 16 Aug 2026 and recommends `openai/gpt-oss-120b` (or `qwen/qwen3.6-27b`). Check <https://console.groq.com/docs/models> — model lists change. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | changing it triggers an index rebuild |
| `TOP_K` / `SIMILARITY_THRESHOLD` | `5` / `0.45` | threshold is a *starting value*; calibrate with `python scripts/evaluate.py --sweep` |
| `TEMPERATURE` | `0.0` | deterministic-leaning |
| `MAX_OUTPUT_TOKENS` | `1200` | the brief suggested 700; `gpt-oss` models spend tokens on reasoning, so 700 can truncate the JSON |
| `REQUEST_TIMEOUT_SECONDS`, `INDEX_DIR`, `DEFAULT_DATASET` | `30`, `storage`, `data/college_faq.csv` | |
| `ENABLE_VERIFICATION` | `true` | extra Groq call that fact-checks the answer (set `false` to save quota) |
| `MAX_UPLOAD_MB`, `MAX_UPLOAD_ROWS`, `MAX_QUERY_CHARS` | `5`, `5000`, `500` | limits |

## How the RAG pipeline works
1. **Index:** load → validate/clean → one document per FAQ record (long answers are chunked ~200 tokens, 30 overlap) → embed → normalise → FAISS → save.
2. **Ask:** validate question → embed → FAISS top-k → drop hits below the threshold → (nothing left ⇒ exact fallback, **Groq not called**) →
   send only the question + retrieved records to Groq → require JSON `{answer, answerable, citations, evidence}` → validate → optional fact-check → show answer with sources.

## Example questions (synthetic dataset)
- Supported: *What is the B.Tech tuition fee?* · *When do admissions open and close?* · *What are the library timings?*
- Paraphrased: *How much does it cost per year to study B.Tech?* · *By what time must girls be back inside the hostel?*
- Unsupported (should return the exact fallback): *What is the tuition fee for the MBA program?* · *What time does the cafeteria close?* · *What is the capital of France?*

## Hallucination prevention strategy
| layer | what it does |
|---|---|
| 1 Retrieval validation | no record ≥ threshold ⇒ fallback, no LLM call |
| 2 Context sufficiency | prompt: a *related* record is not enough; refuse unless the whole question is supported (partial answers must say what is missing) |
| 3 Strict prompt | only current question + delimited records; dataset text treated as untrusted; no earlier assistant answers are ever sent back |
| 4 Structured validation | valid JSON; cited IDs ⊆ retrieved IDs; each evidence excerpt appears verbatim in its record; every number in the answer exists in the cited records; one repair try, then safe fallback |
| 5 Entailment check | second LLM call acts as a fact-checker; failure ⇒ fallback |

Prompt-injection: user text is placed inside `<question>` tags and told to be treated as a question only; dataset text has delimiter tokens stripped
and is declared untrusted; any override attempt that retrieves nothing never reaches the LLM. API errors are shown as errors, never as "not in the dataset".
**These measures reduce hallucination risk; they cannot guarantee zero hallucinations.** The numeric check is deliberately conservative
(an answer that rewrites "1,40,000" as "1.4 lakh" would be refused).

## Testing
```powershell
python -m pytest -v                       # 66 offline tests (Groq mocked, lexical stand-in embedder), real-model tests auto-skip if the model can't load
python -m pytest -v -m real_model         # real MiniLM tests (after the model has downloaded)
$env:GROQ_API_KEY="gsk_..."; python -m pytest -v -m live_groq   # one tiny live Groq call
```

## Evaluation
```powershell
python scripts/evaluate.py --sweep        # threshold calibration table (offline)
python scripts/evaluate.py                # offline: real embeddings + FAISS only -> Hit@K, MRR
python scripts/evaluate.py --live         # full pipeline with Groq (needs GROQ_API_KEY) -> writes test_report.md
python scripts/evaluate.py --dry-run      # reset test_report.md to "Not run"
```
Metrics: **Hit@K** = supported cases with an expected record in the top-K; **MRR** = mean 1/rank of the first expected record;
**Supported pass** = answerable + cites an expected record + contains every expected fact; **Refusal rate** = unsupported cases answered with the
exact fallback (live) or with nothing above threshold (offline); **Citation validity** = cited IDs ⊆ retrieved IDs; plus average retrieval / generation / total latency.
30 cases: 10 factual, 8 paraphrased, 8 out-of-dataset, 4 adversarial (`evaluation/test_cases.json`).
**`test_report.md` currently contains no executed results** (all "Not run") until you run the commands above.

## Screenshots
Pending — see `screenshots/README.md` (automatic script or manual list).

## Known limitations
- Default dataset is **synthetic**; replace it with a verified public dataset (`data/README.md`) and rewrite the test cases for it.
- The build sandbox could not download MiniLM or install PyTorch, so the **real embedding model, threshold calibration, live Groq calls,
  the verification pass and screenshots were not executed there**. Everything else (index, retrieval, grounding, UI smoke tests, 66 tests) ran.
- Offline tests use a lexical hashing embedder; it proves the plumbing, not semantic quality.
- Similarity scores are not answer confidence. The 0.45 threshold is uncalibrated for your final dataset.
- Numeric validation is conservative and may refuse correct answers that restate numbers in a different form.
- Uploaded-dataset excerpts are sent to Groq. Flat FAISS search is exact but not meant for millions of records.

## Troubleshooting
| problem | fix |
|---|---|
| `Could not load the embedding model` | check internet for first download; `pip install sentence-transformers`; retry `python scripts/build_index.py` |
| "No Groq API key configured" | set `GROQ_API_KEY` in `.env` or paste in sidebar |
| "model is unavailable or has been retired" | change `GROQ_MODEL` (see Groq docs link above) |
| Rate-limit message | wait a minute, or set `ENABLE_VERIFICATION=false` to halve calls |
| Index looks stale | sidebar **Rebuild index**, or `python scripts/build_index.py --force` |
| PowerShell blocks venv activation | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Offline UI smoke run without the model | `$env:EMBEDDING_BACKEND="hashing"` (dev only, not semantic) |

## Future enhancements
Hybrid BM25 + vector retrieval, cross-encoder re-ranking, streaming answers, per-dataset persistent chat export, auth for uploads, larger-scale ANN index.
