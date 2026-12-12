"""Shared fixtures. Standard tests use a deterministic lexical embedder and a scripted fake LLM,
so they run offline. Real-model tests are marked `real_model` and skip if the model can't load."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chatbot import DataSageChatbot  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.embeddings import HashingEmbedder  # noqa: E402
from src.preprocessing import build_documents  # noqa: E402
from src.retriever import Retriever  # noqa: E402
from src.vector_store import VectorStore, compute_fingerprint  # noqa: E402

DATASET = ROOT / "data" / "college_faq.csv"


class FakeLLM:
    """Returns queued responses (strings, or exceptions to raise) and records every call."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, json_mode=True):
        self.calls.append(messages)
        item = self.responses.pop(0) if self.responses else json.dumps({"supported": True, "unsupported_claims": []})
        if isinstance(item, Exception):
            raise item
        return item


def good_json(record_id, excerpt, answer, extra_ids=()):
    ids = [record_id, *extra_ids]
    return json.dumps({"answer": answer, "answerable": True, "citations": ids,
                       "evidence": [{"record_id": i, "excerpt": excerpt} for i in ids[:1]]})


@pytest.fixture(scope="session")
def dataset():
    return load_dataset(DATASET)


@pytest.fixture(scope="session")
def embedder():
    return HashingEmbedder()


@pytest.fixture(scope="session")
def documents(dataset):
    df, _ = dataset
    return build_documents(df, "college_faq.csv")


@pytest.fixture(scope="session")
def store(documents, embedder):
    fp = compute_fingerprint(documents, embedder.model_name, 200, 30)
    return VectorStore.build(documents, embedder.embed_documents([d.text for d in documents]), fp, embedder.model_name)


@pytest.fixture()
def retriever(embedder, store):
    return Retriever(embedder, store, top_k=5, threshold=0.25)


def make_bot(retriever, llm, verify=False):
    return DataSageChatbot(retriever, llm, enable_verification=verify)


@pytest.fixture()
def real_embedder():
    from src.embeddings import SentenceTransformerEmbedder
    emb = SentenceTransformerEmbedder()
    try:
        emb.dimension
    except Exception:
        pytest.skip("Sentence-Transformers model not available (offline or not installed)")
    return emb
