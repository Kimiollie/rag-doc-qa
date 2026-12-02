"""Tests for ragqa/index.py. Uses the local embedding model, no API."""
import numpy as np
import pytest

from ragqa.index import build_index, embed, load_index, search

CHUNKS = [
    {"file": "test.pdf", "page": 1, "text": "Cats are small animals that like to sleep and drink milk."},
    {"file": "test.pdf", "page": 2, "text": "The bank raised interest rates to fight inflation."},
    {"file": "test.pdf", "page": 3, "text": "Football is played by two teams of eleven players."},
    {"file": "test.pdf", "page": 4, "text": "Paris is the capital city of France."},
]


@pytest.fixture(scope="module")
def embeddings():
    return embed([chunk["text"] for chunk in CHUNKS])


def test_search_returns_k_results(embeddings):
    results = search("Tell me about pets", embeddings, CHUNKS, k=3)
    assert len(results) == 3


def test_results_are_in_score_order(embeddings):
    results = search("Tell me about pets", embeddings, CHUNKS, k=4)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_best_result_is_the_right_chunk(embeddings):
    results = search("What do cats like to do?", embeddings, CHUNKS, k=1)
    assert results[0]["page"] == 1


def test_embeddings_have_length_one(embeddings):
    lengths = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(lengths, 1.0)


def test_save_and_load(tmp_path):
    build_index(CHUNKS, index_dir=tmp_path)
    loaded_embeddings, loaded_chunks = load_index(tmp_path)
    assert loaded_chunks == CHUNKS
    assert loaded_embeddings.shape == (len(CHUNKS), 384)