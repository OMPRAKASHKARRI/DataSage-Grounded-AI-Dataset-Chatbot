"""Load, validate and clean CSV / JSON datasets with Pandas.

Files are only ever *parsed as data* (pandas.read_csv / json parsing). Nothing inside
an uploaded file is executed or evaluated.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Optional, Union

import pandas as pd

from src.constants import (COL_ANSWER, COL_CATEGORY, COL_ID, COL_QUESTION,
                           COL_SOURCE_URL, SUPPORTED_EXTENSIONS)
from src.exceptions import DatasetError
from src.utils import normalize_whitespace

Source = Union[str, Path, BinaryIO]


@dataclass
class DatasetStats:
    """Processing statistics shown in the UI and used in reports."""

    dataset_name: str
    original_records: int
    valid_records: int
    duplicates_removed: int
    missing_removed: int
    columns: list[str] = field(default_factory=list)


@dataclass
class ColumnMapping:
    """Maps user columns to canonical names. Use `text` alone for non-FAQ datasets."""

    answer: Optional[str] = None
    question: Optional[str] = None
    category: Optional[str] = None
    id: Optional[str] = None
    source_url: Optional[str] = None
    text: Optional[str] = None  # single free-text column (used as the answer)


def _read_raw(source: Source, filename: str) -> pd.DataFrame:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DatasetError(f"Unsupported file type '{ext or 'unknown'}'. Please use a .csv or .json file.")
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise DatasetError(f"Dataset file not found: {path.name}")
            raw = path.read_bytes()
        else:
            raw = source.read()
            if isinstance(raw, str):
                raw = raw.encode("utf-8")
        text = raw.decode("utf-8-sig")  # handles UTF-8 and UTF-8 with BOM
    except UnicodeDecodeError as exc:
        raise DatasetError("The file is not valid UTF-8 text.") from exc
    except OSError as exc:
        raise DatasetError(f"Could not read the dataset file: {exc.strerror or 'I/O error'}") from exc

    if not text.strip():
        raise DatasetError("The dataset file is empty.")
    try:
        if ext == ".csv":
            return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
        data = json.loads(text)
        if isinstance(data, dict):  # {"records": [...]} or {"data": [...]}
            lists = [v for v in data.values() if isinstance(v, list)]
            data = lists[0] if lists else [data]
        if not isinstance(data, list):
            raise DatasetError("JSON must contain a list of records.")
        return pd.json_normalize(data).astype(str) if data else pd.DataFrame()
    except DatasetError:
        raise
    except (pd.errors.ParserError, pd.errors.EmptyDataError, json.JSONDecodeError, ValueError) as exc:
        raise DatasetError(f"The file is malformed and could not be parsed ({type(exc).__name__}).") from exc


def read_columns(source: Source, filename: str) -> pd.DataFrame:
    """Read a file untouched so the UI can show a preview and let the user map columns."""
    df = _read_raw(source, filename)
    if df.empty:
        raise DatasetError("The dataset contains no records.")
    return df


def auto_mapping(columns: list[str]) -> ColumnMapping:
    """Guess a mapping from common column names (case-insensitive)."""
    lower = {c.lower().strip(): c for c in columns}

    def pick(*names: str) -> Optional[str]:
        return next((lower[n] for n in names if n in lower), None)

    return ColumnMapping(
        question=pick("question", "query", "q", "title", "user_query"),
        answer=pick("answer", "response", "a", "reply", "chatbot_response"),
        category=pick("category", "topic", "intent", "section"),
        id=pick("id", "record_id", "faq_id", "doc_id"),
        source_url=pick("source_url", "url", "link", "source"),
        text=pick("text", "content", "body", "description"),
    )


def clean_dataframe(df: pd.DataFrame, dataset_name: str, mapping: Optional[ColumnMapping] = None,
                    max_rows: Optional[int] = None) -> tuple[pd.DataFrame, DatasetStats]:
    """Apply column mapping, normalise text, drop missing/duplicate rows, assign IDs."""
    if df is None or df.empty:
        raise DatasetError("The dataset contains no records.")
    original_columns = [str(c) for c in df.columns]
    df = df.copy()
    df.columns = original_columns
    mapping = mapping or auto_mapping(original_columns)

    answer_col = mapping.answer or mapping.text
    if not answer_col:
        raise DatasetError("Missing required column: an 'answer' (or single 'text') column was not found. "
                           f"Available columns: {', '.join(original_columns)}")
    for label, col in [("answer", answer_col), ("question", mapping.question), ("category", mapping.category),
                       ("id", mapping.id), ("source_url", mapping.source_url)]:
        if col and col not in df.columns:
            raise DatasetError(f"Mapped {label} column '{col}' does not exist in the file.")

    original_count = len(df)
    if max_rows and original_count > max_rows:
        raise DatasetError(f"The dataset has {original_count} rows; the limit is {max_rows}.")

    out = pd.DataFrame({
        COL_ID: df[mapping.id] if mapping.id else "",
        COL_CATEGORY: df[mapping.category] if mapping.category else "",
        COL_QUESTION: df[mapping.question] if mapping.question and mapping.question != answer_col else "",
        COL_ANSWER: df[answer_col],
        COL_SOURCE_URL: df[mapping.source_url] if mapping.source_url else "",
    })
    out["row_number"] = range(1, len(out) + 1)  # 1-based row in the original file
    for col in [COL_ID, COL_CATEGORY, COL_QUESTION, COL_ANSWER, COL_SOURCE_URL]:
        out[col] = out[col].map(normalize_whitespace)

    before = len(out)
    out = out[out[COL_ANSWER] != ""]
    if mapping.question and not mapping.text:  # FAQ datasets need both sides
        out = out[out[COL_QUESTION] != ""]
    missing_removed = before - len(out)

    before = len(out)
    key = out[COL_QUESTION].str.lower() + "||" + out[COL_ANSWER].str.lower()
    out = out[~key.duplicated(keep="first")]
    duplicates_removed = before - len(out)

    if out.empty:
        raise DatasetError("No valid records remained after cleaning (missing or duplicate content).")

    out = out.reset_index(drop=True)
    ids = out[COL_ID].tolist()
    seen: set[str] = set()
    for i, rid in enumerate(ids):  # fill blank IDs; make duplicates unique
        rid = rid or f"R{i + 1:04d}"
        while rid in seen:
            rid = f"{rid}_{i + 1}"
        seen.add(rid)
        ids[i] = rid
    out[COL_ID] = ids

    stats = DatasetStats(dataset_name=dataset_name, original_records=original_count, valid_records=len(out),
                         duplicates_removed=duplicates_removed, missing_removed=missing_removed,
                         columns=original_columns)
    return out, stats


def load_dataset(source: Source, filename: Optional[str] = None, mapping: Optional[ColumnMapping] = None,
                 max_rows: Optional[int] = None) -> tuple[pd.DataFrame, DatasetStats]:
    """Load a CSV/JSON file and return (clean DataFrame, stats)."""
    name = filename or (Path(source).name if isinstance(source, (str, Path)) else "uploaded")
    raw = _read_raw(source, name)
    return clean_dataframe(raw, Path(name).name, mapping, max_rows)
