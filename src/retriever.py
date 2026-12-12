"""Semantic retrieval: embed query -> FAISS top-k -> threshold -> dedupe."""
from __future__ import annotations

import time
from typing import Optional

from src.embeddings import Embedder
from src.exceptions import QueryValidationError
from src.models import RetrievalOutcome, RetrievedDocument
from src.utils import normalize_for_match, normalize_whitespace
from src.vector_store import VectorStore


def validate_query(query: str, max_chars: int = 500) -> str:
    """Return the cleaned query or raise a user-friendly QueryValidationError."""
    cleaned = normalize_whitespace(query)
    if not cleaned:
        raise QueryValidationError("Please type a question.")
    if len(cleaned) > max_chars:
        raise QueryValidationError(f"Your question is too long ({len(cleaned)} characters). "
                                   f"Please keep it under {max_chars}.")
    return cleaned


class Retriever:
    """Finds the dataset records most similar to a question.

    A high similarity score only means 'topically related'. It is never proof the
    requested fact exists - that is checked later by the grounding layers.
    """

    def __init__(self, embedder: Embedder, store: VectorStore, top_k: int = 5, threshold: float = 0.45,
                 max_query_chars: int = 500) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.threshold = threshold
        self.max_query_chars = max_query_chars

    def retrieve(self, query: str, top_k: Optional[int] = None, threshold: Optional[float] = None,
                 category: Optional[str] = None) -> RetrievalOutcome:
        start = time.perf_counter()
        q = validate_query(query, self.max_query_chars)
        k = top_k or self.top_k
        thr = self.threshold if threshold is None else threshold

        qvec = self.embedder.embed_query(q)
        # With a category filter, search the whole (small) index then filter, so filtering never hides good hits.
        fetch = self.store.size if category else k
        hits = self.store.search(qvec, fetch)
        if category:
            hits = [(d, s) for d, s in hits if d.category.lower() == category.lower()]
        hits = sorted(hits, key=lambda h: h[1], reverse=True)[:k]

        candidates = [RetrievedDocument(document=d, score=s, rank=i + 1) for i, (d, s) in enumerate(hits)]
        relevant, seen_ids, seen_text = [], set(), set()
        for r in candidates:
            norm = normalize_for_match(r.document.text)
            if r.score < thr or r.document.doc_id in seen_ids or norm in seen_text:
                continue
            seen_ids.add(r.document.doc_id)
            seen_text.add(norm)
            relevant.append(r)
        return RetrievalOutcome(query=q, candidates=candidates, relevant=relevant, threshold=thr, top_k=k,
                                retrieval_time=time.perf_counter() - start)
