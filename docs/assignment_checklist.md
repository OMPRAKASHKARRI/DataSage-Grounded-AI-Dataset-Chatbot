# Assignment checklist (status is honest: ✅ done & executed · 🟡 implemented, needs your local verification · ⏳ pending)

| Requirement | Status | Where |
|---|---|---|
| Dataset loading CSV/JSON, cleaning, duplicates, missing, stats | ✅ (tested) | `src/data_loader.py`, `tests/test_data_loader.py` |
| Default dataset included | 🟡 **synthetic**, not public — replace & document before submitting | `data/`, `data/README.md` |
| Documents + chunking with metadata | ✅ | `src/preprocessing.py` |
| Sentence-Transformers all-MiniLM-L6-v2, normalised, 384-d validation | 🟡 code done; model could not be downloaded in sandbox | `src/embeddings.py` |
| FAISS IndexFlatIP, persistence (no pickle), fingerprint, isolation | ✅ (tested with stand-in embedder) | `src/vector_store.py` |
| Retrieval top-k + threshold + dedupe + category filter | ✅ | `src/retriever.py` |
| Groq integration, env-configurable model, retries, errors | 🟡 mocked-tested; **never called live** | `src/llm.py` |
| Strict grounding (5 layers), exact fallback, citation validation | ✅ logic tested with mocks; 🟡 live behaviour unverified | `src/grounding.py`, `src/prompt_builder.py`, `src/chatbot.py` |
| Streamlit chat UI, sources, sidebar, upload, explorer, evaluation page | ✅ smoke-tested with Streamlit AppTest; 🟡 visual check needed | `app.py`, `pages/`, `src/ui.py` |
| ≥10 test questions (30 written) | ✅ written; ⏳ **results not executed** | `evaluation/test_cases.json` |
| `test_report.md` with real results | ⏳ currently all "Not run" — run `scripts/evaluate.py --live` | `test_report.md` |
| Automated tests | ✅ 66 passed, 2 skipped (real-model/live) in the build sandbox | `tests/` |
| README, architecture, interview guide | ✅ | `README.md`, `docs/` |
| Screenshots (7) | ⏳ pending real capture | `screenshots/README.md` |
| GitHub submission (repo, no secrets) | ⏳ you: `git init`, push | `.gitignore` provided |

## Your remaining steps
1. Install deps, create `.env` with your Groq key, run `python scripts/build_index.py` and `python -m pytest -v -m real_model`.
2. Replace the synthetic dataset with a verified public one (or keep it but state clearly it is synthetic); update `data/README.md` and `evaluation/test_cases.json`.
3. `python scripts/evaluate.py --sweep`, pick a threshold, set it in `.env`.
4. `python scripts/evaluate.py` then `python scripts/evaluate.py --live`; inspect failures honestly.
5. Capture the 7 screenshots. 6. Push to GitHub. 7. Read `docs/interview_guide.md`.
