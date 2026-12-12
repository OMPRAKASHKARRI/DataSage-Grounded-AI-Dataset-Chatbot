"""Pydantic data models shared across the pipeline."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class Document(BaseModel):
    """One searchable unit (a whole FAQ record, or one chunk of a long record)."""

    doc_id: str
    record_id: str
    dataset_name: str
    category: str = ""
    row_number: int
    question: str = ""
    answer: str
    chunk_id: int = 0
    chunk_count: int = 1
    source_url: str = ""
    text: str  # the exact text that is embedded


class RetrievedDocument(BaseModel):
    """A Document plus its cosine similarity to the query."""

    document: Document
    score: float
    rank: int


class RetrievalOutcome(BaseModel):
    """Result of one retrieval call."""

    query: str
    candidates: list[RetrievedDocument] = Field(default_factory=list)  # all top-k hits
    relevant: list[RetrievedDocument] = Field(default_factory=list)  # hits above threshold, deduplicated
    threshold: float
    top_k: int
    retrieval_time: float = 0.0


class GroundedAnswer(BaseModel):
    """Validated structured answer produced by the LLM."""

    answer: str
    answerable: bool
    citations: list[str] = Field(default_factory=list)
    evidence: dict[str, str] = Field(default_factory=dict)  # record_id -> verbatim excerpt


class SourceInfo(BaseModel):
    record_id: str
    category: str = ""
    question: str = ""
    answer: str = ""
    evidence: str = ""
    score: float = 0.0
    source_url: str = ""
    cited: bool = False


class ChatResult(BaseModel):
    """What the UI / evaluation scripts receive from the chatbot service."""

    question: str
    answer: str
    answerable: bool = False
    sources: list[SourceInfo] = Field(default_factory=list)  # cited records only
    retrieved_records: list[SourceInfo] = Field(default_factory=list)  # all retrieved candidates
    similarity_scores: list[float] = Field(default_factory=list)
    retrieval_time: float = 0.0
    generation_time: float = 0.0
    total_response_time: float = 0.0
    fallback_reason: Optional[str] = None
    error: Optional[str] = None
    llm_called: bool = False
