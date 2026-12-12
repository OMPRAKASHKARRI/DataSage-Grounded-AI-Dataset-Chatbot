"""Build (or rebuild) the FAISS index for a dataset.  Usage: python scripts/build_index.py [--dataset PATH] [--force]"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.embeddings import create_embedder  # noqa: E402
from src.exceptions import DataSageError  # noqa: E402
from src.pipeline import build_index_bundle  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--force", action="store_true", help="rebuild even if a valid index exists")
    a = ap.parse_args()
    s = Settings.from_env()
    path = Path(a.dataset) if a.dataset else s.default_dataset
    try:
        df, stats = load_dataset(path)
        print(f"Loaded {stats.valid_records}/{stats.original_records} records from {stats.dataset_name} "
              f"(duplicates removed: {stats.duplicates_removed}, missing removed: {stats.missing_removed})")
        embedder = create_embedder(s.embedding_backend, s.embedding_model)
        t = time.perf_counter()
        b = build_index_bundle(df, stats.dataset_name, s, embedder, a.force)
        print(f"{'Built' if b.rebuilt else 'Loaded existing'} index: {b.store.size} documents, dim={b.store.index.d}, "
              f"fingerprint={b.store.fingerprint}, {time.perf_counter() - t:.1f}s -> {s.index_dir / b.store.fingerprint}")
    except DataSageError as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
