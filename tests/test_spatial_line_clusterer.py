"""Unit tests for SpatialLineClusterer."""

from __future__ import annotations

import numpy as np
import pytest

from meme_organizer.extraction.ocr.spatial_line_clusterer import SpatialLineClusterer


def test_cluster_empty_boxes() -> None:
    clusterer = SpatialLineClusterer()
    assert clusterer.cluster_and_merge([]) == []


def test_cluster_and_merge_horizontal_line() -> None:
    clusterer = SpatialLineClusterer(vertical_overlap_ratio=0.5, max_horizontal_gap_ratio=1.8)
    # Three word boxes on the same baseline: "господи" (x: 10..50), "пожалуйста" (x: 60..120)
    word1 = np.array([[10, 100], [50, 100], [50, 130], [10, 130]], dtype=np.float32)
    word2 = np.array([[60, 102], [120, 102], [120, 132], [60, 132]], dtype=np.float32)

    merged = clusterer.cluster_and_merge([word2, word1])  # Shuffled input order
    assert len(merged) == 1
    # Check bounding box spans x: 10..120 and y: 100..132
    assert merged[0][0][0] == pytest.approx(10.0)
    assert merged[0][0][1] == pytest.approx(100.0)
    assert merged[0][2][0] == pytest.approx(120.0)
    assert merged[0][2][1] == pytest.approx(132.0)


def test_cluster_and_merge_distinct_vertical_lines() -> None:
    clusterer = SpatialLineClusterer()
    # Line 1: top
    line1 = np.array([[10, 20], [80, 20], [80, 45], [10, 45]], dtype=np.float32)
    # Line 2: bottom
    line2 = np.array([[15, 120], [90, 120], [90, 145], [15, 145]], dtype=np.float32)

    merged = clusterer.cluster_and_merge([line2, line1])  # Bottom first
    assert len(merged) == 2
    # Ensure top-to-bottom reading order
    assert merged[0][0][1] < merged[1][0][1]
