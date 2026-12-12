"""Glue that assembles the indexing + QA pipelines (used by the app and the scripts)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from src.chatbot import DataSageChatbot
from src.config import Settings
from src.embeddings import Embedder
from src.exceptions import LLMError
from src.llm import GroqLLM
from src.models import Document
from src.preprocessing import build_documents
from src.retriever import Retriever
from src.vector_store import VectorStore, load_or_build_index


@dataclass
class IndexBundle:
    """Everything produced by the indexing pipeline for one dataset."""

    dataset_name: str
    documents: list[Document]
    store: VectorStore
    rebuilt: bool


def build_index_bundle(df: pd.DataFrame, dataset_name: str, settings: Settings, embedder: Embedder,
                       force_rebuild: bool = False) -> IndexBundle:
    """Dataset rows -> Documents -> embeddings -> FAISS index (loaded from disk when still valid)."""
    docs = build_documents(df, dataset_name, settings.chunk_tokens, settings.chunk_overlap_tokens,
                           embedder.token_len())
    store, rebuilt = load_or_build_index(docs, embedder, settings.index_dir, settings.chunk_tokens,
                                         settings.chunk_overlap_tokens, force_rebuild)
    return IndexBundle(dataset_name, docs, store, rebuilt)


def make_llm(settings: Settings, api_key: Optional[str] = None) -> tuple[Optional[GroqLLM], Optional[str]]:
    """Return (llm, error_message). A missing/invalid configuration yields (None, message)."""
    try:
        return GroqLLM(api_key or settings.groq_api_key, settings.groq_model, settings.temperature,
                       settings.max_output_tokens, settings.request_timeout_seconds), None
    except LLMError as exc:
        return None, str(exc)


def make_chatbot(bundle: IndexBundle, embedder: Embedder, settings: Settings,
                 api_key: Optional[str] = None) -> DataSageChatbot:
    retriever = Retriever(embedder, bundle.store, settings.top_k, settings.similarity_threshold,
                          settings.max_query_chars)
    llm, err = make_llm(settings, api_key)
    return DataSageChatbot(retriever, llm, settings.enable_verification, settings.max_context_chars, err)
