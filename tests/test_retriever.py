import pytest

from src.exceptions import QueryValidationError
from src.retriever import Retriever, validate_query


def test_supported_question_retrieves_expected_record(retriever):
    out = retriever.retrieve("What is the B.Tech tuition fee?")
    assert out.relevant and out.relevant[0].document.record_id == "G028"
    assert out.relevant[0].score >= out.threshold
    assert [r.rank for r in out.candidates] == list(range(1, len(out.candidates) + 1))


def test_threshold_filters_everything_for_unrelated_query(retriever):
    out = retriever.retrieve("Who won the football world cup in Brazil?", threshold=0.9)
    assert out.candidates and out.relevant == []


def test_top_k_and_category_filter(retriever):
    assert len(retriever.retrieve("fee", top_k=3).candidates) == 3
    out = retriever.retrieve("fee", top_k=5, category="Hostel", threshold=0.0)
    assert out.candidates and all(c.document.category == "Hostel" for c in out.candidates)


def test_duplicate_chunks_removed(embedder, store):
    r = Retriever(embedder, store, top_k=5, threshold=0.0)
    ids = [x.document.doc_id for x in r.retrieve("library timings").relevant]
    assert len(ids) == len(set(ids))


def test_query_validation():
    assert validate_query("  hello   world ") == "hello world"
    with pytest.raises(QueryValidationError):
        validate_query("   ")
    with pytest.raises(QueryValidationError):
        validate_query("x" * 501)
