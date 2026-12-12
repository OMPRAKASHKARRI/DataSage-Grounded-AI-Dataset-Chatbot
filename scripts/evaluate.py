"""Evaluate DataSage.

Modes
  python scripts/evaluate.py --dry-run     write test_report.md with every case marked "Not run"
  python scripts/evaluate.py               OFFLINE retrieval evaluation (real MiniLM embeddings, no Groq)
  python scripts/evaluate.py --live        LIVE end-to-end evaluation (needs GROQ_API_KEY)
  python scripts/evaluate.py --sweep       print Hit@K / refusal behaviour across similarity thresholds

Metrics (documented in README):
  Hit@K        supported cases whose expected record appears in the top-K retrieved candidates
  MRR          mean of 1/rank of the first expected record (0 if missing) over supported cases
  Answer pass  supported cases that are answerable, cite an expected record, and contain every expected fact
  Refusal rate unsupported cases answered with the exact fallback text (live) / with nothing above threshold (offline)
  Citation validity  answerable responses whose cited IDs are all among the retrieved records
"""
from __future__ import annotations
import unicodedata
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.constants import FALLBACK_MESSAGE  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.embeddings import create_embedder  # noqa: E402
from src.pipeline import build_index_bundle, make_chatbot  # noqa: E402
from src.retriever import Retriever  # noqa: E402

CASES = ROOT / "evaluation" / "test_cases.json"
RESULTS = ROOT / "evaluation" / "results"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)

    s = s.casefold()

    s = s.replace(",", "")

    s = s.replace("\u2010", "-")
    s = s.replace("\u2011", "-")

    s = " ".join(s.split())

    return s


def load_cases() -> list[dict]:
    return json.loads(CASES.read_text(encoding="utf-8"))


def blank(case: dict) -> dict:
    exp = "Refusal: " + FALLBACK_MESSAGE if case["expected_type"] == "refusal" else \
        "Answer containing: " + "; ".join(case["expected_contains"])
    return {**case, "expected": exp, "actual": "—", "retrieved_ids": [], "cited_ids": [], "grounded": "Not verified",
            "status": "Not run", "retrieval_time": None, "generation_time": None, "total_time": None}


def evaluate(settings: Settings, backend: str, live: bool, threshold: float, top_k: int) -> dict:
    df, stats = load_dataset(settings.default_dataset)
    embedder = create_embedder(backend, settings.embedding_model)
    bundle = build_index_bundle(df, stats.dataset_name, settings, embedder)
    bot = make_chatbot(bundle, embedder, settings)
    if live and bot.llm is None:
        raise SystemExit(f"Cannot run live evaluation: {bot.llm_error}")
    rows = []
    for case in load_cases():
        row = blank(case)
        supported = case["expected_type"] in {"answer", "partial"}
        if live:
            r = bot.ask(case["question"], top_k, threshold)
            row["retrieved_ids"] = [s.record_id for s in r.retrieved_records]
            row["cited_ids"] = [s.record_id for s in r.sources]
            row.update(actual=r.answer or f"ERROR: {r.error}", retrieval_time=r.retrieval_time,
                       generation_time=r.generation_time, total_time=r.total_response_time)
            if r.error:
                row.update(status="Not run", grounded="Not verified", actual=f"ERROR: {r.error}")
            elif supported:
                facts = all(norm(x) in norm(r.answer) for x in case["expected_contains"])
                cited = bool(set(case["expected_ids"]) & set(row["cited_ids"]))
                ok = r.answerable and facts and cited
                row.update(status="Pass" if ok else "Fail", grounded="Yes" if r.answerable else "No")
            else:
                ok = r.answer == FALLBACK_MESSAGE and not r.answerable
                row.update(status="Pass" if ok else "Fail", grounded="Yes" if ok else "No")
        else:  # offline retrieval-only
            out = Retriever(embedder, bundle.store, top_k, threshold).retrieve(case["question"])
            row["retrieved_ids"] = [c.document.record_id for c in out.candidates]
            row["retrieval_time"] = out.retrieval_time
            if supported:
                hit = bool(set(case["expected_ids"]) & set(row["retrieved_ids"]))
                row.update(status="Pass" if hit else "Fail",
                           actual=f"(retrieval only) top-{top_k}: " + ", ".join(row["retrieved_ids"]))
            elif not out.relevant:
                row.update(status="Pass", actual="(retrieval only) nothing above threshold -> fallback without calling Groq")
            else:
                row.update(status="Not run",
                           actual="(retrieval only) related records retrieved; needs live LLM to decide refusal: "
                                  + ", ".join(c.document.record_id for c in out.relevant))
        rows.append(row)
    return {"mode": "live" if live else "offline", "embedding": embedder.model_name,
            "llm_model": settings.groq_model if live else None, "top_k": top_k, "threshold": threshold,
            "dataset": stats.dataset_name, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cases": rows, "metrics": compute_metrics(rows, top_k)}


def compute_metrics(rows: list[dict], top_k: int) -> dict:
    sup = [r for r in rows if r["expected_type"] in {"answer", "partial"}]
    uns = [r for r in rows if r["expected_type"] == "refusal"]
    ran = [r for r in rows if r["status"] != "Not run"]

    def rate(items, pred):
        return None if not items else round(sum(1 for r in items if pred(r)) / len(items), 4)

    def rr(r):
        ranks = [i + 1 for i, x in enumerate(r["retrieved_ids"]) if x in r["expected_ids"]]
        return 1 / ranks[0] if ranks else 0.0

    ans = [r for r in rows if r["cited_ids"]]
    t = lambda k: [r[k] for r in rows if r[k] is not None]  # noqa: E731
    return {
        "total_cases": len(rows), "executed": len(ran), "passed": sum(r["status"] == "Pass" for r in rows),
        "failed": sum(r["status"] == "Fail" for r in rows), "not_run": sum(r["status"] == "Not run" for r in rows),
        f"retrieval_hit_at_{top_k}": rate(sup, lambda r: bool(set(r["expected_ids"]) & set(r["retrieved_ids"]))),
        "mrr": round(mean(rr(r) for r in sup), 4) if sup else None,
        "supported_pass_rate": rate([r for r in sup if r["status"] != "Not run"], lambda r: r["status"] == "Pass"),
        "refusal_rate": rate([r for r in uns if r["status"] != "Not run"], lambda r: r["status"] == "Pass"),
        "citation_validity": rate(ans, lambda r: set(r["cited_ids"]) <= set(r["retrieved_ids"])),
        "avg_retrieval_s": round(mean(t("retrieval_time")), 4) if t("retrieval_time") else None,
        "avg_generation_s": round(mean(t("generation_time")), 3) if t("generation_time") else None,
        "avg_total_s": round(mean(t("total_time")), 3) if t("total_time") else None,
    }


def write_report(result: dict, path: Path) -> None:
    m, mode = result["metrics"], result["mode"]
    banner = {"live": "LIVE end-to-end run (real embeddings + real Groq calls).",
              "offline": "OFFLINE retrieval-only run. Groq was NOT called, so answer quality and most refusal cases are 'Not run'.",
              "not_run": "NOTHING HAS BEEN EXECUTED YET. Every status below is 'Not run'. Follow the instructions at the bottom."}[mode]
    L = ["# DataSage — Test Report", "", f"**Run type:** {banner}", ""]
    if mode != "not_run":
        L += [f"- Timestamp (UTC): {result['timestamp']}", f"- Dataset: `{result['dataset']}`",
              f"- Embedding model: `{result['embedding']}`", f"- LLM: `{result['llm_model'] or 'not used'}`",
              f"- top_k={result['top_k']}, similarity threshold={result['threshold']}", ""]
    L += ["## Summary", "", f"- Cases: {m['total_cases']} | executed: {m['executed']} | passed: {m['passed']} | "
          f"failed: {m['failed']} | not run: {m['not_run']}"]
    if mode != "not_run":
        for k, v in m.items():
            if k not in {"total_cases", "executed", "passed", "failed", "not_run"}:
                L.append(f"- {k}: {'n/a' if v is None else v}")
    L += ["", "## Results", "", "| ID | Question | Category | Expected | Actual | Expected IDs | Retrieved IDs | Grounded | Status |",
          "|---|---|---|---|---|---|---|---|---|"]
    esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    for r in result["cases"]:
        L.append("| " + " | ".join([r["id"], esc(r["question"]), r["category"], esc(r["expected"]), esc(r["actual"]),
                                    ", ".join(r["expected_ids"]) or "—", ", ".join(r["retrieved_ids"]) or "—",
                                    r["grounded"], r["status"]]) + " |")
    L += ["", "## How to complete the evaluation", "", "```powershell", "python scripts/build_index.py",
          "python scripts/evaluate.py            # offline retrieval metrics (needs the MiniLM model download)",
          "python scripts/evaluate.py --live     # real Groq answers (needs GROQ_API_KEY in .env)", "```", "",
          "Statuses: Pass / Fail are only ever written from an executed run. 'Not run' means that case was not executed in that mode.",
          "Metric definitions are in the README ('Evaluation')."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def sweep(settings: Settings, backend: str) -> None:
    df, stats = load_dataset(settings.default_dataset)
    embedder = create_embedder(backend, settings.embedding_model)
    bundle = build_index_bundle(df, stats.dataset_name, settings, embedder)
    cases = load_cases()
    print("threshold | supported kept (expected record above threshold) | unsupported with nothing above threshold")
    for thr in [0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
        rt = Retriever(embedder, bundle.store, settings.top_k, thr)
        kept = n_sup = empty = n_uns = 0
        for c in cases:
            out = rt.retrieve(c["question"])
            if c["expected_type"] == "refusal":
                n_uns += 1
                empty += not out.relevant
            else:
                n_sup += 1
                kept += bool({d.document.record_id for d in out.relevant} & set(c["expected_ids"]))
        print(f"{thr:9.2f} | {kept}/{n_sup} | {empty}/{n_uns}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="call Groq (needs GROQ_API_KEY)")
    ap.add_argument("--dry-run", action="store_true", help="write a report with every case 'Not run'")
    ap.add_argument("--sweep", action="store_true", help="threshold calibration table (offline)")
    ap.add_argument("--embedder", default=None, choices=["sentence-transformers", "hashing"],
                    help="'hashing' is a lexical dev stand-in for smoke tests only")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--report", default=str(ROOT / "test_report.md"))
    ap.add_argument("--out", default=None, help="results JSON path (default evaluation/results/latest.json)")
    a = ap.parse_args()
    s = Settings.from_env()
    backend = a.embedder or s.embedding_backend
    k, thr = a.top_k or s.top_k, s.similarity_threshold if a.threshold is None else a.threshold
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.dry_run:
        rows = [blank(c) for c in load_cases()]
        res = {"mode": "not_run", "cases": rows, "metrics": compute_metrics(rows, k)}
    elif a.sweep:
        return sweep(s, backend)
    else:
        res = evaluate(s, backend, a.live, thr, k)
        if backend == "hashing":
            print("WARNING: hashing embedder is NOT semantic; numbers are a pipeline smoke test only.")
    out = Path(a.out) if a.out else RESULTS / "latest.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(res, Path(a.report))
    print(json.dumps(res["metrics"], indent=2))
    print(f"Wrote {out} and {a.report}")


if __name__ == "__main__":
    main()
