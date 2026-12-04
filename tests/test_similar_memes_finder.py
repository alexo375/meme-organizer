"""Tests for SimilarMemesFinder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from meme_organizer.data.embedding_store import EmbeddingStore
from meme_organizer.retrieval.similar_memes_finder import SimilarMemesFinder

if TYPE_CHECKING:
    from pathlib import Path


def test_find_similar_combines_visual_and_audio_channels(tmp_path: Path) -> None:
    db_path = tmp_path / "embeddings.db"
    store = EmbeddingStore(db_path=db_path)

    store.put_batch(
        {
            "q": np.array([1.0, 0.0], dtype=np.float32),
            "vis_match": np.array([0.95, 0.31], dtype=np.float32),
            "aud_match": np.array([0.0, 1.0], dtype=np.float32),
            "noise": np.array([0.0, 1.0], dtype=np.float32),
        },
        modality="visual",
        model_id="dinov2-small",
    )
    store.put_batch(
        {
            "q": np.array([1.0, 0.0], dtype=np.float32),
            "aud_match": np.array([0.99, 0.10], dtype=np.float32),
            "noise": np.array([0.0, 1.0], dtype=np.float32),
        },
        modality="audio",
        model_id="ast-audioset",
    )

    finder = SimilarMemesFinder(db_path=db_path, visual_threshold=0.80, audio_threshold=0.97)
    matches = finder.find_similar("q", ["vis_match", "aud_match", "noise"], top_k=5)

    assert len(matches) == 2
    by_hash = {m.file_hash: m for m in matches}
    assert by_hash["vis_match"].matched_by == "visual"
    assert by_hash["aud_match"].matched_by == "audio"
    assert "noise" not in by_hash
