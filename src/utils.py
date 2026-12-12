"""Small shared helpers."""
from __future__ import annotations

import logging
import re
import unicodedata

_WS = re.compile(r"\s+")


def normalize_whitespace(text: object) -> str:
    """Collapse runs of whitespace, strip, and normalise unicode (NFC)."""
    if text is None:
        return ""
    s = str(text)
    if s.lower() in {"nan", "none", "null"}:
        return ""
    return _WS.sub(" ", unicodedata.normalize("NFC", s)).strip()


def normalize_for_match(text: str) -> str:
    """Lower-case, strip punctuation/extra spaces - used to compare evidence with records."""
    return _WS.sub(" ", re.sub(r"[^\w\s%.:/@-]", " ", text.lower())).strip()


def get_logger(name: str) -> logging.Logger:
    """Module logger. We never log API keys or raw dataset rows."""
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return logger
