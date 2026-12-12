"""Streamlit helpers shared by the chat page and the other pages (UI only; no business logic)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT, Settings
from src.constants import APP_NAME, APP_SUBTITLE, APP_TITLE
from src.data_loader import ColumnMapping, DatasetStats, auto_mapping, clean_dataframe, read_columns
from src.embeddings import create_embedder
from src.dataset_library import PREFIX, list_datasets, load_saved_dataset, save_dataset
from src.exceptions import DataSageError
from src.pipeline import IndexBundle, build_index_bundle


CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.ds-hero h1 {margin-bottom: 0; font-weight: 700; letter-spacing: -0.02em;
  background: linear-gradient(90deg,#4F46E5,#2563EB); -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.ds-hero p {color: #4B5563; font-size: 1.05rem; margin-top: .25rem;}
.ds-card {border: 1px solid #E5E7EB; border-left: 4px solid #4F46E5; border-radius: 8px; padding: .75rem 1rem;
  margin-bottom: .6rem; background: #FAFAFF;}
.ds-card.ds-muted {border-left-color: #9CA3AF; background: #F9FAFB;}
.ds-meta {color: #374151; font-size: .85rem;}
@media (prefers-color-scheme: dark) {
  .ds-hero p, .ds-meta {color: #D1D5DB;} .ds-card {background: #1F2335; border-color: #374151;}
  .ds-card.ds-muted {background: #1B1F2A;}
}
</style>
"""


def setup_page(title: str = APP_NAME, icon: str = "🧠") -> Settings:
    """Must be the first Streamlit call on every page."""
    st.set_page_config(page_title=f"{title} · {APP_NAME}", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("settings", Settings.from_env())
    return st.session_state["settings"]


def hero() -> None:
    st.markdown(f'<div class="ds-hero"><h1>🧠 {APP_TITLE}</h1><p>{APP_SUBTITLE}</p></div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_embedder(backend: str, model_name: str):
    """One shared embedder per process (the model loads lazily on first use)."""
    return create_embedder(backend, model_name)


@st.cache_resource(show_spinner=False)
def get_bundle(_df: pd.DataFrame, dataset_name: str, content_key: str, backend: str, model_name: str,
               chunk_tokens: int, chunk_overlap: int, force: bool) -> IndexBundle:
    """Cached per (dataset content + indexing config). `content_key` is the cache key for the dataframe."""
    s: Settings = st.session_state["settings"]
    return build_index_bundle(_df, dataset_name, s, get_embedder(backend, model_name), force)


def available_datasets() -> dict[str, Path]:
    data_dir = PROJECT_ROOT / "data"
    return {p.name: p for p in sorted(list(data_dir.glob("*.csv")) + list(data_dir.glob("*.json")))}


def load_active_dataset(settings: Settings) -> tuple[pd.DataFrame, DatasetStats, str]:
    """Return (df, stats, key) for the dataset currently selected in the sidebar."""
    from src.data_loader import load_dataset
    choice = st.session_state.get("dataset_choice")
    if isinstance(choice, str) and choice.startswith(PREFIX):
        df, stats = load_saved_dataset(settings.index_dir / "uploads", choice)
        return df, stats, choice
    name = choice if choice in available_datasets() else settings.default_dataset.name
    path = available_datasets().get(name, settings.default_dataset)
    cache = st.session_state.setdefault("_ds_cache", {})
    if name not in cache:
        cache[name] = load_dataset(path)
    df, stats = cache[name]
    return df, stats, name


def content_key(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16]


def upload_widget(settings: Settings) -> None:
    """Sidebar expander: upload CSV/JSON, map columns, validate and activate."""
    with st.expander("⬆️ Upload your own dataset"):
        st.caption("Uploaded datasets are saved locally and shared by sessions of this app. Do not upload confidential data. Retrieved excerpts are sent to Groq when answering questions.")
        f = st.file_uploader("CSV or JSON", type=["csv", "json"], key="uploader")
        if f is None:
            return
        if f.size > settings.max_upload_mb * 1024 * 1024:
            st.error(f"File is larger than {settings.max_upload_mb} MB.")
            return
        try:
            f.seek(0)
            raw = read_columns(f, f.name)
        except DataSageError as exc:
            st.error(str(exc))
            return
        cols = list(raw.columns)
        guess = auto_mapping(cols)
        none = "(none)"
        opts = [none] + cols
        pick = lambda g: opts.index(g) if g in opts else 0  # noqa: E731
        st.dataframe(raw.head(5), width="stretch", hide_index=True)
        single = st.checkbox("Single text column (not Q&A)", value=guess.answer is None and guess.text is not None)
        if single:
            text_col = st.selectbox("Text column", cols, index=cols.index(guess.text) if guess.text in cols else 0)
            q_col = ans_col = none
        else:
            q_col = st.selectbox("Question column", opts, index=pick(guess.question))
            ans_col = st.selectbox("Answer column", opts, index=pick(guess.answer or guess.text))
            text_col = None
        cat_col = st.selectbox("Category column", opts, index=pick(guess.category))
        id_col = st.selectbox("ID column", opts, index=pick(guess.id))
        if st.button("Validate & use this dataset", type="primary"):
            m = ColumnMapping(source_url=guess.source_url, answer=None if single or ans_col == none else ans_col,
                              question=None if q_col == none else q_col, text=text_col,
                              category=None if cat_col == none else cat_col, id=None if id_col == none else id_col)
            try:
                df, stats = clean_dataframe(raw, f.name, m, settings.max_upload_rows)
                dataset_key = save_dataset(settings.index_dir / "uploads", df, stats)
            except DataSageError as exc:
                st.error(str(exc))
                return
            st.session_state["pending_dataset_choice"] = dataset_key
            st.session_state.pop("pending_question", None)
            st.session_state.pop("index_info", None)
            st.rerun()


def sidebar(settings: Settings) -> dict:
    """Render the sidebar and return the user's runtime options."""
    sb = st.sidebar
    sb.header("⚙️ DataSage")
    names = list(available_datasets())
    saved = list_datasets(settings.index_dir / "uploads")
    options = names + list(saved)
    if not options:
        sb.error("No datasets available. Add a CSV or JSON file to the data folder.")
        st.stop()
    default_choice = settings.default_dataset.name if settings.default_dataset.name in options else options[0]
    pending = st.session_state.pop("pending_dataset_choice", None)
    if pending in options:
        st.session_state["dataset_choice"] = pending
    elif st.session_state.get("dataset_choice") not in options:
        st.session_state["dataset_choice"] = default_choice
    sb.selectbox("Dataset", options, index=None, key="dataset_choice",
                 format_func=lambda key: saved.get(key, key))
    with sb:
        upload_widget(settings)
        if saved and st.button("↩︎ Switch back to default dataset"):
            st.session_state["pending_dataset_choice"] = default_choice
            st.session_state.pop("pending_question", None)
            st.rerun()
    sb.subheader("Retrieval")
    top_k = sb.slider("Top-k records", 1, 10, settings.top_k)
    thr = sb.slider("Similarity threshold", 0.0, 1.0, float(settings.similarity_threshold), 0.01,
                    help="Cosine similarity cut-off. A score shows topical similarity, not answer confidence.")
    sb.subheader("Language model")
    sb.text_input("Groq API key (session only)", type="password", key="api_key_input",
                  help="Kept in memory for this browser session only. Never saved or logged.")
    api_key = st.session_state.get("api_key_input") or settings.groq_api_key
    sb.caption(f"Model: `{settings.groq_model}`")
    sb.caption("API key: ✅ configured" if api_key else "API key: ❌ missing (add GROQ_API_KEY to .env or enter above)")
    return {"top_k": top_k, "threshold": thr, "api_key": api_key}
