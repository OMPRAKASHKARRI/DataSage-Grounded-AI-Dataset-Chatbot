"""Central orchestration of the question-answering pipeline (no Streamlit imports)."""
from __future__ import annotations

import time
from typing import Optional

from src.constants import FALLBACK_MESSAGE
from src.exceptions import DataSageError, InvalidLLMResponseError, LLMError, QueryValidationError
from src.grounding import looks_like_injection, parse_and_validate, verify_entailment
from src.models import ChatResult, RetrievalOutcome, RetrievedDocument, SourceInfo
from src.prompt_builder import build_messages, build_repair_messages
from src.retriever import Retriever, validate_query
from src.utils import get_logger

log = get_logger(__name__)


def _to_source(r: RetrievedDocument, cited: bool = False, evidence: str = "") -> SourceInfo:
    d = r.document
    return SourceInfo(record_id=d.record_id, category=d.category, question=d.question, answer=d.answer,
                      evidence=evidence, score=round(r.score, 4), source_url=d.source_url, cited=cited)


class DataSageChatbot:
    """retrieve -> filter -> prompt -> LLM -> validate -> (verify) -> cited answer.

    `llm` may be None (e.g. no API key yet): retrieval still works and the answer step
    reports a clear configuration error instead of guessing.
    """

    def __init__(self, retriever: Retriever, llm=None, enable_verification: bool = True,
                 max_context_chars: int = 6000, llm_error: Optional[str] = None) -> None:
        self.retriever = retriever
        self.llm = llm
        self.enable_verification = enable_verification
        self.max_context_chars = max_context_chars
        self.llm_error = llm_error

    def ask(self, question: str, top_k: Optional[int] = None, threshold: Optional[float] = None,
            category: Optional[str] = None) -> ChatResult:
        t0 = time.perf_counter()
        try:
            q = validate_query(question, self.retriever.max_query_chars)
        except QueryValidationError as exc:
            return ChatResult(question=question, answer="", error=str(exc), fallback_reason="invalid_input",
                              total_response_time=time.perf_counter() - t0)
        if looks_like_injection(q):
            log.info("Possible prompt-injection pattern in user question (handled by strict grounding).")

        try:
            outcome = self.retriever.retrieve(q, top_k, threshold, category)
        except DataSageError as exc:
            return ChatResult(question=q, answer="", error=str(exc), total_response_time=time.perf_counter() - t0)

        base = dict(question=q, retrieval_time=outcome.retrieval_time,
                    retrieved_records=[_to_source(r) for r in outcome.candidates],
                    similarity_scores=[round(r.score, 4) for r in outcome.candidates])

        # Layer 1: nothing relevant -> exact fallback, Groq is NOT called.
        if not outcome.relevant:
            return ChatResult(**base, answer=FALLBACK_MESSAGE, answerable=False,
                              fallback_reason="no_record_above_threshold",
                              total_response_time=time.perf_counter() - t0)

        if self.llm is None:
            return ChatResult(**base, answer="", error=self.llm_error or "The language model is not configured.",
                              total_response_time=time.perf_counter() - t0)
        return self._generate(q, outcome, base, t0)

    def _generate(self, q: str, outcome: RetrievalOutcome, base: dict, t0: float) -> ChatResult:
        messages, included = build_messages(q, outcome.relevant, self.max_context_chars)
        g0 = time.perf_counter()
        try:
            grounded, fallback_reason = self._answer_with_repair(messages, included)
            if grounded is not None and grounded.answerable and self.enable_verification:  # Layer 5
                if verify_entailment(self.llm, grounded, included) is not True:
                    grounded, fallback_reason = None, "verification_failed"
        except LLMError as exc:  # technical failure: shown as an error, NOT as "not in dataset"
            return ChatResult(**base, answer="", error=str(exc), llm_called=True,
                              generation_time=time.perf_counter() - g0,
                              total_response_time=time.perf_counter() - t0)
        gen_time = time.perf_counter() - g0

        if grounded is None or not grounded.answerable:
            reason = fallback_reason or "insufficient_context"
            return ChatResult(**base, answer=FALLBACK_MESSAGE, answerable=False, fallback_reason=reason,
                              llm_called=True, generation_time=gen_time,
                              total_response_time=time.perf_counter() - t0)

        cited_ids = set(grounded.citations)
        sources = [_to_source(r, True, grounded.evidence.get(r.document.record_id, ""))
                   for r in included if r.document.record_id in cited_ids]
        retrieved = [_to_source(r, r.document.record_id in cited_ids) for r in outcome.candidates]
        base["retrieved_records"] = retrieved
        return ChatResult(**base, answer=grounded.answer, answerable=True, sources=sources, llm_called=True,
                          generation_time=gen_time, total_response_time=time.perf_counter() - t0)

    def _answer_with_repair(self, messages: list[dict], included: list[RetrievedDocument]):
        """Call the LLM; on an invalid structure make at most ONE repair attempt, else safe fallback."""
        raw = self.llm.complete(messages, json_mode=True)
        try:
            return parse_and_validate(raw, included), None
        except InvalidLLMResponseError as first:
            log.info("Invalid LLM output (%s); attempting one repair.", first)
        raw2 = self.llm.complete(build_repair_messages(messages, raw), json_mode=True)
        try:
            return parse_and_validate(raw2, included), None
        except InvalidLLMResponseError as second:
            log.info("Repair failed (%s); returning safe fallback.", second)
            return None, "invalid_llm_output"
