"""Embedding backends. Production uses Sentence Transformers (all-MiniLM-L6-v2, CPU)."""
from __future__ import annotations

import hashlib
import re
from typing import Callable, Optional, Protocol

import numpy as np

from src.constants import DEFAULT_EMBEDDING_MODEL
from src.exceptions import EmbeddingError


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return float32 unit vectors (so inner product == cosine similarity)."""
    v = np.asarray(vectors, dtype=np.float32)
    if v.ndim == 1:
        v = v.reshape(1, -1)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(v / norms, dtype=np.float32)


class Embedder(Protocol):
    model_name: str

    @property
    def dimension(self) -> int: ...
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def token_len(self) -> Optional[Callable[[str], int]]: ...


class SentenceTransformerEmbedder:
    """Lazy-loaded Sentence Transformers wrapper (one shared model instance)."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._dimension: Optional[int] = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name, device="cpu")
                self._dimension = int(self._model.get_sentence_embedding_dimension())
            except Exception as exc:  # download/offline/import problems
                raise EmbeddingError(
                    f"Could not load the embedding model '{self.model_name}'. Check your internet connection "
                    "for the first download and that sentence-transformers is installed.") from exc
        return self._model

    @property
    def dimension(self) -> int:
        self._load()
        assert self._dimension is not None
        return self._dimension

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise EmbeddingError("No text to embed.")
        model = self._load()
        try:
            vecs = model.encode(texts, batch_size=self.batch_size, show_progress_bar=False,
                                convert_to_numpy=True, normalize_embeddings=False)
        except Exception as exc:
            raise EmbeddingError("Embedding generation failed.") from exc
        vecs = l2_normalize(vecs)
        if vecs.shape[1] != self._dimension:
            raise EmbeddingError(f"Unexpected embedding size {vecs.shape[1]} (expected {self._dimension}).")
        return vecs

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])

    def token_len(self) -> Optional[Callable[[str], int]]:
        """Tokenizer-aware word cost for chunking (None if the model is unavailable)."""
        try:
            tok = self._load().tokenizer
            return lambda w: len(tok.tokenize(w))
        except EmbeddingError:
            return None


class HashingEmbedder:
    """Deterministic lexical stand-in (hashed bag of words, 384-d) for offline tests/smoke runs.

    NOT semantic: it only captures word overlap. Never use it to claim retrieval quality.
    """

    _STOP = {"the", "a", "an", "of", "to", "is", "are", "do", "does", "i", "my", "for", "and", "in", "on", "at",
             "what", "how", "can", "me", "you", "your", "it", "be", "by", "with", "or", "there", "any"}

    def __init__(self, dim: int = 384) -> None:
        self.model_name = f"hashing-{dim}"
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self._dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok in self._STOP:
                continue
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self._dim] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._vec(text))

    def token_len(self) -> Optional[Callable[[str], int]]:
        return None


def create_embedder(backend: str, model_name: str) -> Embedder:
    """Factory used by the app and scripts."""
    if backend == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name)
