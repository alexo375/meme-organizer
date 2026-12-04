"""Tests for AudioEmbeddingExtractor."""

from __future__ import annotations

from typing import TYPE_CHECKING

from meme_organizer.data.audio_embedding_extractor import AudioEmbeddingExtractor

if TYPE_CHECKING:
    from pathlib import Path


def test_audio_extractor_skips_images_and_missing_files(tmp_path: Path) -> None:
    extractor = AudioEmbeddingExtractor(silver_dir=tmp_path)
    records = [
        {"file_hash": "h1", "silver_filename": "img.jpg", "media_type": "image"},
        {"file_hash": "h2", "silver_filename": "missing.mp4", "media_type": "video"},
    ]
    assert extractor.extract(records) == {}
    assert extractor.extract([]) == {}
