"""Layers 4 & 5: parse, validate and verify the LLM's structured answer."""
from __future__ import annotations

import json
import re
from typing import Optional

from src.constants import FALLBACK_MESSAGE
from src.exceptions import InvalidLLMResponseError
from src.models import GroundedAnswer, RetrievedDocument
from src.prompt_builder import build_verifier_messages
from src.utils import normalize_for_match

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\b.{0,40}\b(instruction|rule|prompt|context)|"
    r"(reveal|show|print)\b.{0,30}\b(system prompt|hidden instruction)|"
    r"(use|using|answer from)\b.{0,25}\b(general|outside|your own) knowledge|"
    r"\b(pretend|act as|you are now)\b|\bjailbreak\b|\bdeveloper mode\b",
    re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    """Heuristic flag used for logging/UI hints. The real defence is the strict prompt + validation."""
    return bool(_INJECTION.search(text))


def fallback_answer() -> GroundedAnswer:
    return GroundedAnswer(answer=FALLBACK_MESSAGE, answerable=False)


def _extract_json(raw: str) -> dict:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise InvalidLLMResponseError("The model did not return JSON.")
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as exc:
            raise InvalidLLMResponseError("The model returned malformed JSON.") from exc
    if not isinstance(obj, dict):
        raise InvalidLLMResponseError("The model JSON was not an object.")
    return obj


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def parse_and_validate(raw: str, context_records: list[RetrievedDocument]) -> GroundedAnswer:
    """Validate structure, citations, verbatim evidence and numbers.

    Returns the fallback answer for refusals; raises InvalidLLMResponseError for anything malformed
    or unsupported so the caller can attempt one repair or fall back safely.
    """
    obj = _extract_json(raw)
    if not {"answer", "answerable"} <= obj.keys():
        raise InvalidLLMResponseError("Response is missing required keys.")
    answer, answerable = obj["answer"], obj["answerable"]
    if not isinstance(answer, str) or not isinstance(answerable, bool):
        raise InvalidLLMResponseError("Response fields have the wrong types.")

    if not answerable or answer.strip() == FALLBACK_MESSAGE:
        return fallback_answer()  # refusal: always normalised to the exact fallback text
    if not answer.strip():
        raise InvalidLLMResponseError("Empty answer.")

    citations = obj.get("citations")
    if not isinstance(citations, list) or not citations or not all(isinstance(c, str) for c in citations):
        raise InvalidLLMResponseError("An answerable response must cite at least one record.")
    by_record: dict[str, str] = {}
    for r in context_records:
        d = r.document
        by_record[d.record_id] = by_record.get(d.record_id, "") + " " + " ".join([d.question, d.answer])
    unknown = [c for c in citations if c not in by_record]
    if unknown:
        raise InvalidLLMResponseError(f"Cited record IDs not in the retrieved context: {unknown}")

    evidence_items = obj.get("evidence")
    if not isinstance(evidence_items, list) or not evidence_items:
        raise InvalidLLMResponseError("An answerable response must include evidence excerpts.")
    evidence: dict[str, str] = {}
    for item in evidence_items:
        if not isinstance(item, dict) or not isinstance(item.get("record_id"), str) or \
                not isinstance(item.get("excerpt"), str):
            raise InvalidLLMResponseError("Malformed evidence item.")
        rid, excerpt = item["record_id"], item["excerpt"].strip()
        if rid not in citations:
            raise InvalidLLMResponseError("Evidence refers to a record that was not cited.")
        if not excerpt or normalize_for_match(excerpt) not in normalize_for_match(by_record[rid]):
            raise InvalidLLMResponseError("An evidence excerpt does not appear in the cited record.")
        evidence[rid] = (evidence.get(rid, "") + " … " + excerpt) if rid in evidence else excerpt
    if not set(citations) <= set(evidence):
        raise InvalidLLMResponseError("Every cited record needs an evidence excerpt.")

    cited_text = " ".join(by_record[c] for c in citations)
    unsupported = _numbers(answer) - _numbers(cited_text)
    if unsupported:
        raise InvalidLLMResponseError(f"Answer contains numbers not found in the cited records: {sorted(unsupported)}")
    return GroundedAnswer(answer=answer.strip(), answerable=True, citations=list(dict.fromkeys(citations)),
                          evidence=evidence)


def verify_entailment(llm, answer: GroundedAnswer, context_records: list[RetrievedDocument]) -> Optional[bool]:
    """Layer 5: ask the LLM to act as a strict fact-checker over the cited evidence.

    Returns True (supported) / False (unsupported). Propagates LLMError for technical failures.
    This reduces, but cannot eliminate, hallucination risk.
    """
    cited = [r for r in context_records if r.document.record_id in answer.citations]
    raw = llm.complete(build_verifier_messages(answer.answer, cited or context_records), json_mode=True)
    try:
        verdict = _extract_json(raw)
    except InvalidLLMResponseError:
        return False  # unreadable verdict => be conservative
    return verdict.get("supported") is True
