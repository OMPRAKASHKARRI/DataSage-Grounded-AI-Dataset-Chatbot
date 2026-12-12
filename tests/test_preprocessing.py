from src.preprocessing import build_documents, chunk_text


def test_short_records_become_single_documents(dataset, documents):
    df, _ = dataset
    assert len(documents) == len(df)
    d = documents[0]
    assert d.text.startswith("Category: Admissions\nQuestion:") and "Answer:" in d.text
    assert d.record_id == "G001" and d.chunk_id == 0 and d.row_number == 1
    assert d.source_url.startswith("synthetic://") and d.dataset_name == "college_faq.csv"


def test_long_answer_is_chunked_with_overlap_and_nothing_lost(dataset):
    df, _ = dataset
    df = df.iloc[:1].copy()
    words = [f"w{i}" for i in range(300)]
    df.loc[0, "answer"] = " ".join(words)
    docs = build_documents(df, "x", chunk_tokens=100, chunk_overlap=20)
    assert len(docs) > 2
    assert all(d.record_id == "G001" and d.chunk_count == len(docs) for d in docs)
    assert len({d.doc_id for d in docs}) == len(docs)
    covered = set()
    for d in docs:
        covered |= set(d.answer.split())
    assert covered == set(words)  # no words lost
    first, second = docs[0].answer.split(), docs[1].answer.split()
    assert set(first[-20:]) & set(second[:25])  # overlap exists


def test_chunk_text_edge_cases():
    assert chunk_text("", 10, 2) == []
    assert chunk_text("a b c", 10, 2) == ["a b c"]
    out = chunk_text(" ".join(map(str, range(50))), 10, 3)
    assert all(len(c.split()) <= 10 for c in out)
