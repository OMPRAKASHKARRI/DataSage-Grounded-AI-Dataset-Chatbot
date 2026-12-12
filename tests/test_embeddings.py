import numpy as np
import pytest

from src.embeddings import HashingEmbedder, l2_normalize


def test_hashing_embedder_shape_dtype_and_norm():
    e = HashingEmbedder()
    v = e.embed_documents(["tuition fee", "hostel rules"])
    assert v.shape == (2, 384) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert np.allclose(e.embed_query("tuition fee"), v[0])  # same model for docs and queries


def test_l2_normalize_handles_zero_vectors():
    out = l2_normalize(np.zeros((1, 4)))
    assert not np.isnan(out).any()


@pytest.mark.real_model
def test_real_minilm_dimension_normalisation_and_semantics(real_embedder):
    assert real_embedder.dimension == 384
    v = real_embedder.embed_documents(["What is the tuition fee?", "How much does the course cost?", "Where is the gym?"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)
    assert float(v[0] @ v[1]) > float(v[0] @ v[2])
