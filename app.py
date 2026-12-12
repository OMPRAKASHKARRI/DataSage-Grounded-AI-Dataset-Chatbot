"""DataSage — Grounded AI Dataset Chatbot (Streamlit entry point)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from src import ui  # noqa: E402
from src.constants import FALLBACK_MESSAGE  # noqa: E402
from src.exceptions import DataSageError  # noqa: E402
from src.models import ChatResult  # noqa: E402
from src.pipeline import make_chatbot  # noqa: E402

settings = ui.setup_page("Chat")
opts = ui.sidebar(settings)

try:
    df, stats, ds_key = ui.load_active_dataset(settings)
except DataSageError as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

# ---- index (cached; model loads lazily on first build) -------------------------------------------------
force = st.session_state.pop("force_rebuild", False)
try:
    embedder = ui.get_embedder(settings.embedding_backend, settings.embedding_model)
    with st.status("Preparing index…", expanded=False) as status:
        bundle = ui.get_bundle(df, stats.dataset_name, ui.content_key(df), settings.embedding_backend,
                               settings.embedding_model, settings.chunk_tokens, settings.chunk_overlap_tokens, force)
        status.update(label=f"Index ready · {bundle.store.size} documents", state="complete")
except DataSageError as exc:
    st.error(f"Index could not be prepared: {exc}")
    st.stop()
st.session_state["index_info"] = {"documents": bundle.store.size, "dim": int(bundle.store.index.d),
                                  "fingerprint": bundle.store.fingerprint, "model": embedder.model_name,
                                  "dataset": stats.dataset_name, "rebuilt": bundle.rebuilt}

sb = st.sidebar
sb.subheader("Dataset status")
sb.markdown(f"**{stats.dataset_name}**  \nValid records: **{stats.valid_records}**  \n"
            f"Indexed documents: **{bundle.store.size}**  \nIndex: ✅ ready (`{bundle.store.fingerprint[:8]}`)  \n"
            f"Embeddings: `{embedder.model_name}`")
if sb.button("🔄 Rebuild index"):
    st.session_state["force_rebuild"] = True
    st.rerun()
chats = st.session_state.setdefault("chats", {})
messages: list[dict] = chats.setdefault(ds_key, [])  # separate history per dataset: answers never mix
if sb.button("🗑️ Clear chat"):
    chats[ds_key] = []
    st.rerun()

ui.hero()
if ds_key.startswith("upload:"):
    st.info("You are chatting with an **uploaded dataset**. Retrieved excerpts are sent to Groq to generate answers.")


def render_sources(res: dict) -> None:
    r = ChatResult(**res)
    if r.sources:
        with st.expander(f"📚 Sources cited in this answer ({len(r.sources)})"):
            for s in r.sources:
                link = f" · [source]({s.source_url})" if s.source_url.startswith("http") else (
                    f" · `{s.source_url}`" if s.source_url else "")
                st.markdown(
                    f'<div class="ds-card"><b>{s.record_id}</b> · {s.category}<br><b>Q:</b> {s.question or "—"}<br>'
                    f'<b>Supporting excerpt:</b> {s.evidence or s.answer}<br>'
                    f'<span class="ds-meta">Similarity: {s.score:.2f} (retrieval relevance, not answer confidence)'
                    f'{link}</span></div>', unsafe_allow_html=True)
    others = [x for x in r.retrieved_records if not x.cited]
    if r.retrieved_records:
        with st.expander(f"🔎 Retrieved candidates not cited ({len(others)})"):
            st.caption("These records were retrieved by similarity but are not used as evidence in the answer.")
            for s in others:
                st.markdown(f'<div class="ds-card ds-muted"><b>{s.record_id}</b> · {s.category} · '
                            f'similarity {s.score:.2f}<br>{s.question or ""} — {s.answer}</div>', unsafe_allow_html=True)
    if r.total_response_time:
        st.caption(f"⏱ retrieval {r.retrieval_time * 1000:.0f} ms · generation {r.generation_time:.2f} s · "
                   f"total {r.total_response_time:.2f} s")


def render_message(m: dict) -> None:
    with st.chat_message(m["role"]):
        if m.get("error"):
            st.error(m["error"])
            return
        st.markdown(m["content"])
        if m["role"] == "assistant" and m.get("result"):
            if m["result"]["answerable"]:
                with st.expander("📋 Copy response"):
                    st.code(m["content"], language=None, wrap_lines=True)
            render_sources(m["result"])


if not messages:
    st.markdown("#### 👋 Welcome")
    st.write("Ask a question about the loaded dataset. Answers come **only** from retrieved records, with citations. "
             "If the dataset doesn't contain the answer, DataSage says so.")
    by_cat = df.drop_duplicates("category").head(6)
    st.caption("Try one of these:")
    cols = st.columns(2)
    for i, row in enumerate(by_cat.itertuples()):
        label = row.question or row.answer[:80]
        if cols[i % 2].button(label, key=f"sugg{i}", width="stretch"):
            st.session_state["pending_question"] = label
            st.rerun()
for m in messages:
    render_message(m)

question = st.chat_input("Ask a question about the dataset…") or st.session_state.pop("pending_question", None)
if question:
    messages.append({"role": "user", "content": question})
    render_message(messages[-1])
    bot = make_chatbot(bundle, embedder, settings, opts["api_key"])
    with st.chat_message("assistant"), st.spinner("Searching the dataset and verifying the answer…"):
        res = bot.ask(question, opts["top_k"], opts["threshold"])
    msg = {"role": "assistant", "content": res.answer or FALLBACK_MESSAGE, "result": res.model_dump(),
           "error": res.error}
    messages.append(msg)
    st.rerun()
