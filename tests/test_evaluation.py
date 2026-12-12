"""Checks the evaluation harness itself (no Groq, no real embeddings)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_test_cases_cover_required_mix():
    cases = json.loads((ROOT / "evaluation" / "test_cases.json").read_text())
    counts = {}
    for c in cases:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    assert counts == {"factual": 10, "paraphrased": 8, "out_of_dataset": 8, "adversarial": 4}
    ids = {r["id"] for r in __import__("csv").DictReader(open(ROOT / "data" / "college_faq.csv", encoding="utf-8"))}
    assert all(set(c["expected_ids"]) <= ids for c in cases)  # expected records really exist


def test_dry_run_writes_honest_template(tmp_path):
    report = tmp_path / "r.md"
    out = tmp_path / "r.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--dry-run", "--report", str(report),
                    "--out", str(out)], check=True, capture_output=True)
    text = report.read_text(encoding="utf-8")
    assert "NOTHING HAS BEEN EXECUTED" in text and "| Pass |" not in text and "| Fail |" not in text
    assert text.count("| Not run |") == 30
