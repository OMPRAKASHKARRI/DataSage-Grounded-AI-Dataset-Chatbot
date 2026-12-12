"""Dataset Explorer: inspect the exact data the chatbot is using."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from src import ui  # noqa: E402
from src.exceptions import DataSageError  # noqa: E402

settings = ui.setup_page("Dataset Explorer", "🗂️")
ui.sidebar(settings)
ui.hero()
st.header("Dataset Explorer")
try:
    df, stats, key = ui.load_active_dataset(settings)
except DataSageError as exc:
    st.error(str(exc))
    st.stop()

c = st.columns(4)
c[0].metric("Original records", stats.original_records)
c[1].metric("Valid records", stats.valid_records)
c[2].metric("Duplicates removed", stats.duplicates_removed)
c[3].metric("Missing-data removed", stats.missing_removed)
st.caption(f"Dataset: **{stats.dataset_name}** · original columns: {', '.join(stats.columns)}")

info = st.session_state.get("index_info")
with st.expander("Indexing statistics", expanded=True):
    if info and info["dataset"] == stats.dataset_name:
        st.write(f"Indexed documents: **{info['documents']}** · vector dimension: **{info['dim']}** · "
                 f"embedding model: `{info['model']}` · index fingerprint: `{info['fingerprint']}`")
    else:
        st.info("Open the **Chat** page once with this dataset selected to build its index; statistics appear here.")

cats = sorted(c for c in df["category"].unique() if c)
left, right = st.columns([2, 3])
chosen = left.multiselect("Filter by category", cats)
term = right.text_input("Search question / answer text")
view = df
if chosen:
    view = view[view["category"].isin(chosen)]
if term:
    mask = view["question"].str.contains(term, case=False, regex=False) | view["answer"].str.contains(term, case=False, regex=False)
    view = view[mask]
st.write(f"Showing **{len(view)}** of {len(df)} records")
if cats:
    st.bar_chart(view["category"].value_counts())
st.dataframe(view[["id", "category", "question", "answer", "source_url", "row_number"]], width="stretch",
             hide_index=True)
if (df["source_url"].str.startswith("synthetic://")).any():
    st.warning("These records are **synthetic sample data** created for development; the source URLs are placeholders. "
               "See data/README.md for how to replace them with a verified public dataset.")
