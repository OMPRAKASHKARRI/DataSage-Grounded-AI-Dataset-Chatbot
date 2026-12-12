"""FAISS (IndexFlatIP over normalised vectors = cosine similarity) with safe persistence.

Persistence uses faiss.write_index + a JSON metadata file. No pickle anywhere.
Each (dataset content + indexing config) gets its own folder named by a fingerprint,
so one dataset can never read another dataset's index.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from src.constants import INDEX_SCHEMA_VERSION
from src.embeddings import Embedder
from src.exceptions import IndexError_
from src.models import Document
from src.utils import get_logger

log = get_logger(__name__)


def compute_fingerprint(documents: list[Document], embedding_model: str, chunk_tokens: int, chunk_overlap: int) -> str:
    """Deterministic hash of dataset content + indexing configuration."""
    h = hashlib.sha256()
    h.update(f"{INDEX_SCHEMA_VERSION}|{embedding_model}|{chunk_tokens}|{chunk_overlap}".encode())
    for d in documents:
        h.update(f"{d.doc_id}\x1f{d.text}\x1f{d.category}\x1f{d.source_url}\x1e".encode())
    return h.hexdigest()[:16]


class VectorStore:
    """Wraps a FAISS flat inner-product index plus parallel document metadata."""

    def __init__(self, index: faiss.Index, documents: list[Document], fingerprint: str, model_name: str) -> None:
        if index.ntotal != len(documents):
            raise IndexError_("Index and metadata are out of sync.")
        self.index = index
        self.documents = documents
        self.fingerprint = fingerprint
        self.model_name = model_name

    @property
    def size(self) -> int:
        return int(self.index.ntotal)

    @classmethod
    def build(cls, documents: list[Document], embeddings: np.ndarray, fingerprint: str, model_name: str) -> "VectorStore":
        if not documents:
            raise IndexError_("Cannot build an index from zero documents.")
        emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(documents):
            raise IndexError_("Embedding count does not match document count.")
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        return cls(index, documents, fingerprint, model_name)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Document, float]]:
        """Return up to k (document, cosine score) pairs, best first."""
        if self.size == 0:
            return []
        q = np.ascontiguousarray(query_vec, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.index.d:
            raise IndexError_(f"Query dimension {q.shape[1]} != index dimension {self.index.d}.")
        k = max(1, min(k, self.size))
        scores, ids = self.index.search(q, k)
        return [(self.documents[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    # ---- persistence -------------------------------------------------
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        meta = {"fingerprint": self.fingerprint, "model_name": self.model_name, "dimension": int(self.index.d),
                "count": len(self.documents), "schema": INDEX_SCHEMA_VERSION,
                "documents": [d.model_dump() for d in self.documents]}
        (directory / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, expected_fingerprint: str) -> "VectorStore":
        index_path, meta_path = directory / "index.faiss", directory / "metadata.json"
        if not index_path.exists() or not meta_path.exists():
            raise IndexError_("Saved index or metadata is missing.")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            index = faiss.read_index(str(index_path))
            docs = [Document(**d) for d in meta["documents"]]
        except Exception as exc:
            raise IndexError_("Saved index is corrupted or unreadable.") from exc
        if meta.get("fingerprint") != expected_fingerprint or meta.get("schema") != INDEX_SCHEMA_VERSION:
            raise IndexError_("Saved index belongs to a different dataset or configuration.")
        if index.ntotal != len(docs) or meta.get("count") != len(docs) or index.d != meta.get("dimension"):
            raise IndexError_("Saved index and metadata are inconsistent.")
        return cls(index, docs, expected_fingerprint, meta.get("model_name", ""))


def load_or_build_index(documents: list[Document], embedder: Embedder, index_dir: Path, chunk_tokens: int,
                        chunk_overlap: int, force_rebuild: bool = False) -> tuple[VectorStore, bool]:
    """Return (store, was_rebuilt). Reuses a saved index only if its fingerprint matches."""
    fp = compute_fingerprint(documents, embedder.model_name, chunk_tokens, chunk_overlap)
    folder = Path(index_dir) / fp
    if not force_rebuild:
        try:
            return VectorStore.load(folder, fp), False
        except IndexError_ as exc:
            log.info("Rebuilding index: %s", exc)
    embeddings = embedder.embed_documents([d.text for d in documents])
    store = VectorStore.build(documents, embeddings, fp, embedder.model_name)
    store.save(folder)
    return store, True
