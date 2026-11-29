"""Unit tests for FastVideoOcrPipeline contract and execution."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

from meme_organizer.extraction.ocr.fast_video_ocr_pipeline import FastVideoOcrPipeline

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def sample_video_path(tmp_path: Path) -> Path:
    out_path = tmp_path / "test_video.mp4"
    fourcc = int(cv2.VideoWriter.fourcc(*"mp4v"))
    writer = cv2.VideoWriter(str(out_path), fourcc, 10.0, (320, 240))
    for i in range(15):
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        # Add static meme caption across all frames
        cv2.putText(frame, "HELLO MEME", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        # Add dynamic moving element below
        cv2.circle(frame, (50 + i * 10, 150), 20, (50, 100, 200), -1)
        writer.write(frame)
    writer.release()
    return out_path


def test_fast_video_ocr_pipeline_execution(sample_video_path: Path) -> None:
    pipeline = FastVideoOcrPipeline(strategy="binary_hash", sample_fps=2.0)
    result, metrics = pipeline.process_video(sample_video_path)

    assert "hello meme" in result.text.lower()
    assert metrics["raw_crops"] > 0
    assert metrics["dedup_crops"] <= metrics["raw_crops"]
    assert metrics["total_ms"] > 0
