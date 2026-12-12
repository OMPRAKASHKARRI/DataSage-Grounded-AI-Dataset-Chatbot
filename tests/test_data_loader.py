import io
import json

import pytest

from src.data_loader import ColumnMapping, load_dataset, read_columns
from src.exceptions import DatasetError


def test_default_csv_loads(dataset):
    df, stats = dataset
    assert stats.valid_records == len(df) >= 100
    assert {"id", "category", "question", "answer", "source_url", "row_number"} <= set(df.columns)
    assert df["id"].is_unique


def test_csv_with_bom_and_whitespace_and_duplicates():
    raw = "\ufeffquestion,answer\n  What  is X? ,  It is   X. \nWhat is X?,It is X.\nWhat is Y?,\n,Orphan\nWhat is Z?,Zed\n"
    df, stats = load_dataset(io.BytesIO(raw.encode("utf-8")), "t.csv")
    assert stats.original_records == 5
    assert stats.duplicates_removed == 1
    assert stats.missing_removed == 2  # blank answer + blank question
    assert stats.valid_records == 2
    assert df.iloc[0]["answer"] == "It is X."  # whitespace normalised
    assert list(df["id"]) == ["R0001", "R0002"]  # generated IDs


def test_json_loading_with_column_mapping(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps([{"q": "Hi?", "a": "Hello", "k": "x1"}, {"q": "Bye?", "a": "Goodbye", "k": "x2"}]))
    df, stats = load_dataset(p, mapping=ColumnMapping(question="q", answer="a", id="k"))
    assert list(df["id"]) == ["x1", "x2"] and stats.valid_records == 2


def test_json_dict_wrapper_and_single_text_column():
    raw = json.dumps({"records": [{"body": "First fact"}, {"body": "Second fact"}]}).encode()
    df, _ = load_dataset(io.BytesIO(raw), "d.json", ColumnMapping(text="body"))
    assert list(df["answer"]) == ["First fact", "Second fact"]


@pytest.mark.parametrize("name,raw,msg", [
    ("a.txt", b"x", "Unsupported"),
    ("a.csv", b"", "empty"),
    ("a.csv", b"question,answer\n", "no records"),
    ("a.json", b"{not json", "malformed"),
    ("a.csv", b"foo,bar\n1,2\n", "Missing required column"),
    ("a.csv", b"\xff\xfe\x00bad", "UTF-8"),
])
def test_invalid_datasets_raise_friendly_errors(name, raw, msg):
    with pytest.raises(DatasetError, match=f"(?i){msg}"):
        load_dataset(io.BytesIO(raw), name)


def test_missing_file_and_bad_mapping(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.csv")
    with pytest.raises(DatasetError, match="does not exist"):
        load_dataset(io.BytesIO(b"question,answer\na,b\n"), "a.csv", ColumnMapping(answer="zzz"))


def test_row_limit_and_preview():
    raw = b"question,answer\n" + b"\n".join(f"q{i},a{i}".encode() for i in range(10))
    with pytest.raises(DatasetError, match="limit"):
        load_dataset(io.BytesIO(raw), "a.csv", max_rows=5)
    assert len(read_columns(io.BytesIO(raw), "a.csv")) == 10


def test_csv_formula_text_is_just_data():
    df, _ = load_dataset(io.BytesIO(b"question,answer\n=1+1,__import__('os').system('x')\n"), "a.csv")
    assert df.iloc[0]["answer"].startswith("__import__")  # kept as plain text, never executed
