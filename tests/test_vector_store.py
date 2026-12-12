import json

import numpy as np
import pytest

from src.exceptions import IndexError_
from src.preprocessing import build_documents
from src.vector_store import VectorStore, compute_fingerprint, load_or_build_index


def test_search_orders_by_cosine_and_handles_large_k(store, embedder):
    hits = store.search(embedder.embed_query("What is the B.Tech tuition fee?"), 5)
    assert len(hits) == 5 and [h[1] for h in hits] == sorted([h[1] for h in hits], reverse=True)
    assert "tuition" in hits[0][0].answer.lower()
    assert len(store.search(embedder.embed_query("fee"), 10_000)) == store.size  # k > size


def test_persistence_roundtrip_and_no_pickle(store, tmp_path):
    store.save(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"index.faiss", "metadata.json"}
    loaded = VectorStore.load(tmp_path, store.fingerprint)
    assert loaded.size == store.size and loaded.documents[3] == store.documents[3]


def test_corrupted_or_mismatched_index_is_rejected(store, tmp_path):
    store.save(tmp_path)
    with pytest.raises(IndexError_):
        VectorStore.load(tmp_path, "different-fingerprint")
    (tmp_path / "metadata.json").write_text("{broken")
    with pytest.raises(IndexError_):
        VectorStore.load(tmp_path, store.fingerprint)
    with pytest.raises(IndexError_):
        VectorStore.load(tmp_path / "missing", "x")


def test_metadata_count_mismatch_detected(store, tmp_path):
    store.save(tmp_path)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    meta["documents"] = meta["documents"][:-1]
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(IndexError_):
        VectorStore.load(tmp_path, store.fingerprint)


def test_empty_build_and_empty_search_guard():
    with pytest.raises(IndexError_):
        VectorStore.build([], np.zeros((0, 4), dtype="float32"), "fp", "m")


def test_index_invalidation_and_dataset_isolation(dataset, documents, embedder, tmp_path):
    s1, rebuilt1 = load_or_build_index(documents, embedder, tmp_path, 200, 30)
    s2, rebuilt2 = load_or_build_index(documents, embedder, tmp_path, 200, 30)
    assert rebuilt1 and not rebuilt2  # second call reuses the saved index
    # changed chunk config -> new fingerprint -> rebuild
    _, rebuilt3 = load_or_build_index(documents, embedder, tmp_path, 100, 30)
    assert rebuilt3
    # changed dataset content -> new fingerprint
    df, _ = dataset
    df2 = df.copy()
    df2.loc[0, "answer"] = "Totally different answer."
    docs2 = build_documents(df2, "college_faq.csv")
    assert compute_fingerprint(docs2, embedder.model_name, 200, 30) != s1.fingerprint
    s4, rebuilt4 = load_or_build_index(docs2, embedder, tmp_path, 200, 30)
    assert rebuilt4 and "Totally different" in s4.documents[0].answer
    assert "Totally different" not in s1.documents[0].answer  # indexes never mix
    # changed embedding model name -> new fingerprint
    assert compute_fingerprint(documents, "other-model", 200, 30) != s1.fingerprint
    # force rebuild
    assert load_or_build_index(documents, embedder, tmp_path, 200, 30, force_rebuild=True)[1]
