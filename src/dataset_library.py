"""Local, single-user library of validated uploaded datasets."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.data_loader import DatasetStats
from src.exceptions import DatasetError

PREFIX = "upload:"
COLUMNS = ["id", "category", "question", "answer", "source_url", "row_number"]


def save_dataset(root: Path, df: pd.DataFrame, stats: DatasetStats) -> str:
    """Persist cleaned records and original cleaning statistics atomically."""
    payload = {"stats": asdict(stats), "records": df[COLUMNS].to_dict(orient="records")}
    content = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    identifier = hashlib.sha256(content).hexdigest()
    temp = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(content)
        os.replace(temp, root / f"{identifier}.json")
    except OSError as exc:
        raise DatasetError("Could not save the uploaded dataset locally.") from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return PREFIX + identifier


def _read(path: Path) -> tuple[pd.DataFrame, DatasetStats]:
    try:
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != path.stem:
            raise ValueError("checksum mismatch")
        payload = json.loads(content)
        stats = DatasetStats(**payload["stats"])
        df = pd.DataFrame(payload["records"], columns=COLUMNS)
        if df.empty or len(df) != stats.valid_records or df.isna().any().any():
            raise ValueError("invalid records")
        return df, stats
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise DatasetError(f"Saved dataset is unreadable: {path.name}") from exc


def list_datasets(root: Path) -> dict[str, str]:
    """Return stable IDs and human-readable names for valid saved datasets."""
    saved = {}
    for path in sorted(root.glob("*.json")):
        try:
            _, stats = _read(path)
        except DatasetError:
            continue
        saved[PREFIX + path.stem] = f"📎 {stats.dataset_name} [{path.stem[:8]}]"
    return saved


def load_saved_dataset(root: Path, key: str) -> tuple[pd.DataFrame, DatasetStats]:
    identifier = key.removeprefix(PREFIX)
    if not key.startswith(PREFIX) or len(identifier) != 64 or any(c not in "0123456789abcdef" for c in identifier):
        raise DatasetError("Invalid saved dataset ID.")
    return _read(root / f"{identifier}.json")
