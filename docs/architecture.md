# Architecture

```mermaid
flowchart LR
  subgraph Indexing
    A[CSV/JSON] --> B[data_loader: validate + clean]
    B --> C[preprocessing: documents + chunks]
    C --> D[embeddings: MiniLM, normalised float32]
    D --> E[(FAISS IndexFlatIP)]
    E --> F[storage/&lt;fingerprint&gt;/ index.faiss + metadata.json]
  end
  subgraph QA
    Q[Question] --> V[validate_query]
    V --> QE[query embedding]
    QE --> S[FAISS top-k]
    S --> T{score >= threshold?}
    T -- none --> FB[Exact fallback, no LLM call]
    T -- some --> P[prompt_builder: delimited context]
    P --> L[Groq LLM, JSON output]
    L --> G[grounding: validate citations, evidence, numbers]
    G --> VR[optional entailment check]
    VR --> OUT[Answer + cited sources]
    G -- invalid x2 --> FB
  end
  F -.loaded by.-> S
```

## Modules
| module | responsibility |
|---|---|
| `config.py`, `constants.py` | env settings; fallback text and names |
| `data_loader.py` | read/validate/clean CSV+JSON, column mapping, stats |
| `preprocessing.py` | records → `Document`s, tokenizer-aware chunking with overlap |
| `embeddings.py` | Sentence-Transformers wrapper (lazy, CPU, normalised); lexical test stand-in |
| `vector_store.py` | FAISS flat inner-product index, JSON metadata, fingerprinting, safe load |
| `retriever.py` | query validation, top-k search, threshold, dedupe, category filter |
| `prompt_builder.py` | strict system prompt, delimiter sanitising, context assembly |
| `llm.py` | Groq SDK wrapper: retries, error mapping |
| `grounding.py` | JSON parsing, citation/evidence/number validation, entailment check |
| `chatbot.py` | orchestration → `ChatResult` (no Streamlit) |
| `pipeline.py` | builds index bundle / chatbot from settings |
| `ui.py`, `app.py`, `pages/` | Streamlit presentation only |

## Grounding layers
1. Retrieval threshold → fallback without calling Groq.
2. Context sufficiency → prompt requires refusal when related-but-insufficient; `answerable=false` → fallback.
3. Strict prompt: only the current question + delimited retrieved records; no prior assistant turns.
4. Structured validation: JSON shape, cited IDs ⊆ retrieved IDs, evidence excerpts appear verbatim in cited records,
   every number in the answer appears in cited records; one repair attempt, then safe fallback.
5. LLM fact-check pass (`ENABLE_VERIFICATION`) over answer vs. cited evidence.

These layers **reduce** hallucination risk; they cannot mathematically guarantee zero hallucinations.

## Index safety
Folder name = SHA-256 fingerprint of (schema version, embedding model, chunk settings, every document's text/category/URL).
Any change ⇒ new folder ⇒ rebuild. Different datasets therefore never share an index. Persistence = `faiss.write_index` + JSON (no pickle).
