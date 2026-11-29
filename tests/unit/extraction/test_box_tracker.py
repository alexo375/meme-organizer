"""Unit tests for spatio-temporal BoxTracker."""

from __future__ import annotations

import cv2
import numpy as np

from meme_organizer.extraction.ocr.box_tracker import BoxTracker


def _create_synthetic_box(xmin: float, ymin: float, w: float, h: float) -> np.ndarray:
    return np.array(
        [[xmin, ymin], [xmin + w, ymin], [xmin + w, ymin + h], [xmin, ymin + h]],
        dtype=np.float32,
    )


def test_iou_identical_boxes() -> None:
    box = _create_synthetic_box(10, 10, 50, 20)
    iou = BoxTracker.compute_iou(box, box)
    assert np.isclose(iou, 1.0)


def test_iou_non_overlapping_boxes() -> None:
    box_a = _create_synthetic_box(10, 10, 50, 20)
    box_b = _create_synthetic_box(100, 100, 50, 20)
    iou = BoxTracker.compute_iou(box_a, box_b)
    assert np.isclose(iou, 0.0)


def test_box_clustering_and_sharpness_selection() -> None:
    tracker = BoxTracker(iou_threshold=0.50)

    # Frame 1: blurry crop
    crop_blurry = np.full((30, 100, 3), 128, dtype=np.uint8)
    box1 = _create_synthetic_box(20, 20, 100, 30)

    # Frame 2: sharp crop with text edges
    crop_sharp = np.full((30, 100, 3), 255, dtype=np.uint8)
    cv2.putText(crop_sharp, "SHARP", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    box2 = _create_synthetic_box(22, 21, 98, 29)

    detections = [
        (0, 0.0, [box1], [crop_blurry]),
        (1, 1.0, [box2], [crop_sharp]),
    ]

    tracks = tracker.cluster_frame_boxes(detections)
    assert len(tracks) == 1
    assert len(tracks[0].boxes) == 2
    assert tracks[0].best_box.frame_idx == 1
    assert tracks[0].best_box.sharpness > 0.0
