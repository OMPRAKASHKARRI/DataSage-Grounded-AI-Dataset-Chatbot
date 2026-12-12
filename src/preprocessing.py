"""Turn cleaned records into searchable Documents (with optional chunking)."""
from __future__ import annotations

from typing import Callable, Optional

import pandas as pd

from src.constants import COL_ANSWER, COL_CATEGORY, COL_ID, COL_QUESTION, COL_SOURCE_URL
from src.models import Document

TokenLen = Callable[[str], int]


def whitespace_token_len(word: str) -> int:
    """Fallback token counter: one token per word."""
    return 1


def chunk_text(text: str, max_tokens: int, overlap: int, token_len: TokenLen = whitespace_token_len) -> list[str]:
    """Split `text` into word-aligned chunks of <= max_tokens with `overlap` tokens shared.

    `token_len(word)` returns how many model tokens a word costs, so passing the
    embedding tokenizer makes the chunking tokenizer-aware. Words are never cut in half
    and no text is dropped.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    overlap = max(0, min(overlap, max_tokens - 1))
    words = text.split()
    if not words:
        return []
    costs = [max(1, token_len(w)) for w in words]
    if sum(costs) <= max_tokens:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(words):
        used, end = 0, start
        while end < len(words) and (used + costs[end] <= max_tokens or end == start):
            used += costs[end]
            end += 1
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        back, kept = end, 0  # step back to create the overlap
        while back > start + 1 and kept + costs[back - 1] <= overlap:
            back -= 1
            kept += costs[back]
        start = max(back, start + 1)
    return chunks


def format_document_text(category: str, question: str, answer: str) -> str:
    """Searchable text. Mirrors the 'Category / Question / Answer' layout."""
    parts = []
    if category:
        parts.append(f"Category: {category}")
    if question:
        parts.append(f"Question: {question}")
    parts.append(f"Answer: {answer}")
    return "\n".join(parts)


def build_documents(df: pd.DataFrame, dataset_name: str, chunk_tokens: int = 200, chunk_overlap: int = 30,
                    token_len: Optional[TokenLen] = None) -> list[Document]:
    """Create one Document per short record, or several overlapping chunks per long record.

    The answer is what gets chunked; category and question are prefixed to every chunk so
    each chunk stays self-explanatory. The prefix cost is deducted from the chunk budget.
    """
    tl = token_len or whitespace_token_len
    docs: list[Document] = []
    for row in df.to_dict("records"):
        category, question, answer = row[COL_CATEGORY], row[COL_QUESTION], row[COL_ANSWER]
        prefix = format_document_text(category, question, "")
        prefix_cost = sum(max(1, tl(w)) for w in prefix.split())
        budget = max(32, chunk_tokens - prefix_cost)
        pieces = chunk_text(answer, budget, chunk_overlap, tl)
        for idx, piece in enumerate(pieces):
            docs.append(Document(
                doc_id=f"{row[COL_ID]}#c{idx}",
                record_id=row[COL_ID],
                dataset_name=dataset_name,
                category=category,
                row_number=int(row["row_number"]),
                question=question,
                answer=piece,
                chunk_id=idx,
                chunk_count=len(pieces),
                source_url=row.get(COL_SOURCE_URL, "") or "",
                text=format_document_text(category, question, piece),
            ))
    return docs
