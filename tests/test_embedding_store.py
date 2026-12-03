"""Tests for EmbeddingStore."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from meme_organizer.data.embedding_store import EmbeddingStore

if TYPE_CHECKING:
    from pathlib import Path


def test_put_batch_and_get_matrix_preserves_order_and_normalizes(tmp_path: Path) -> None:
    store = EmbeddingStore(db_path=tmp_path / "embeddings.db")
    vectors = {
        "h1": np.array([3.0, 4.0], dtype=np.float32),
        "h2": np.array([0.0, 5.0], dtype=np.float32),
    }
    written = store.put_batch(vectors, modality="visual", model_id="m1")
    assert written == 2

    found, matrix = store.get_matrix(["h2", "missing", "h1"], modality="visual", model_id="m1")
    assert found == ["h2", "h1"]
    assert matrix.shape == (2, 2)
    assert matrix.dtype == np.float32
    np.testing.assert_allclose(matrix[0], np.array([0.0, 1.0], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(matrix[1], np.array([0.6, 0.8], dtype=np.float32), atol=1e-6)


def test_missing_hashes_and_model_isolation(tmp_path: Path) -> None:
    store = EmbeddingStore(db_path=tmp_path / "embeddings.db")
    store.put_batch({"h1": np.array([1.0, 0.0], dtype=np.float32)}, modality="text", model_id="m1")

    assert store.missing_hashes(["h1", "h2"], modality="text", model_id="m1") == ["h2"]
    assert store.missing_hashes(["h1", "h2"], modality="text", model_id="m2") == ["h1", "h2"]
    assert store.list_models() == [("text", "m1", 1)]


def test_empty_inputs(tmp_path: Path) -> None:
    store = EmbeddingStore(db_path=tmp_path / "embeddings.db")
    assert store.put_batch({}, modality="audio", model_id="yamnet") == 0
    assert store.missing_hashes([], modality="audio", model_id="yamnet") == []
    found, matrix = store.get_matrix([], modality="audio", model_id="yamnet")
    assert found == []
    assert matrix.shape == (0, 0)
