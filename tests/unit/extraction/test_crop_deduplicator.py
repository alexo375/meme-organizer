"""Unit tests for crop deduplicators."""

from __future__ import annotations

import cv2
import numpy as np

from meme_organizer.extraction.ocr.crop_deduplicator import BinaryHashCropDeduplicator


def test_binary_hash_deduplicates_same_text_different_background() -> None:
    deduplicator = BinaryHashCropDeduplicator(max_hamming_dist=6)

    # Crop 1: Text on pure white background
    crop1 = np.full((40, 150, 3), 255, dtype=np.uint8)
    cv2.putText(crop1, "MEME", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    # Crop 2: Same text with noisy background
    noise = np.random.randint(180, 255, (40, 150, 3), dtype=np.uint8)
    crop2 = noise.copy()
    cv2.putText(crop2, "MEME", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    # Crop 3: Completely distinct text
    crop3 = np.full((40, 150, 3), 255, dtype=np.uint8)
    cv2.putText(crop3, "OTHER", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    unique_indices = deduplicator.deduplicate([crop1, crop2, crop3])
    # Must group crop1 and crop2, but keep crop3 separate
    assert len(unique_indices) == 2
    assert 0 in unique_indices
    assert 2 in unique_indices
