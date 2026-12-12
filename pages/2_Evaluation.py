"""Evaluation page: shows ONLY results that were actually produced by scripts/evaluate.py."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import ui  # noqa: E402
from src.config import PROJECT_ROOT  # noqa: E402

ui.setup_page("Evaluation", "✅")
ui.hero()
st.header("Evaluation")
path = PROJECT_ROOT / "evaluation" / "results" / "latest.json"
if not path.exists():
    st.info("No evaluation has been executed yet. Run `python scripts/evaluate.py` (offline) or "
            "`python scripts/evaluate.py --live` (with Groq), then refresh this page.")
    st.stop()
res = json.loads(path.read_text(encoding="utf-8"))
mode, m = res["mode"], res["metrics"]
if mode == "not_run":
    st.warning("The saved report is a template: **no test has been executed**. All cases are 'Not run'.")
elif mode == "offline":
    st.warning("**Offline retrieval-only evaluation** — Groq was not called. Answer-quality metrics are not available.")
else:
    st.success("**Live evaluation** — real embeddings and real Groq calls.")
if mode != "not_run":
    st.caption(f"Run at {res['timestamp']} · embedding `{res['embedding']}` · LLM `{res['llm_model'] or 'not used'}` · "
               f"top-k {res['top_k']} · threshold {res['threshold']}")
    if res["embedding"].startswith("hashing"):
        st.error("This run used the lexical **hashing** stand-in embedder (smoke test). It says nothing about real retrieval quality.")
cols = st.columns(4)
cols[0].metric("Evaluated questions", m["total_cases"])
cols[1].metric("Passed", m["passed"])
cols[2].metric("Failed", m["failed"])
cols[3].metric("Not run", m["not_run"])
hit = next((v for k, v in m.items() if k.startswith("retrieval_hit_at")), None)
fmt = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
c2 = st.columns(4)
c2[0].metric("Retrieval hit rate", fmt(hit) if mode != "not_run" else "n/a")
c2[1].metric("Grounded answer pass rate", fmt(m["supported_pass_rate"]) if mode == "live" else "n/a")
c2[2].metric("Unsupported refusal rate", fmt(m["refusal_rate"]))
c2[3].metric("Avg response time", "n/a" if m["avg_total_s"] is None else f"{m['avg_total_s']:.2f} s")
df = pd.DataFrame(res["cases"])[["id", "category", "question", "expected", "actual", "expected_ids", "retrieved_ids",
                                 "grounded", "status"]]
st.dataframe(df, width="stretch", hide_index=True)
