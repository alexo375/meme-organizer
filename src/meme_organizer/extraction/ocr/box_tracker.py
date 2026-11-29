"""Spatio-temporal bounding box tracking and clustering across video frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass
class DetectedBox:
    """A detected bounding box on a specific frame."""

    frame_idx: int
    timestamp_s: float
    box: np.ndarray
    crop: np.ndarray
    sharpness: float


@dataclass
class BoxTrack:
    """A cluster of detected boxes across frames representing the same visual text."""

    track_id: int
    boxes: list[DetectedBox]
    best_box: DetectedBox

    def add_box(self, det: DetectedBox) -> None:
        """Append box to cluster and update best representative based on sharpness."""
        self.boxes.append(det)
        if det.sharpness > self.best_box.sharpness:
            self.best_box = det


class BoxTracker:
    """Tracks and clusters text bounding boxes across sequential video frames."""

    def __init__(self, iou_threshold: float = 0.50, max_frame_gap: int = 3) -> None:
        """Initialize tracker with minimum spatial IoU threshold and frame persistence limit."""
        self.iou_threshold = iou_threshold
        self.max_frame_gap = max_frame_gap
        self._next_track_id = 0

    @staticmethod
    def compute_sharpness(crop: np.ndarray) -> float:
        """Compute image sharpness via variance of Laplacian."""
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def get_axis_aligned_bbox(pts: np.ndarray) -> tuple[float, float, float, float]:
        """Convert arbitrary 4-point polygon to (xmin, ymin, xmax, ymax)."""
        xmin = float(np.min(pts[:, 0]))
        ymin = float(np.min(pts[:, 1]))
        xmax = float(np.max(pts[:, 0]))
        ymax = float(np.max(pts[:, 1]))
        return xmin, ymin, xmax, ymax

    @classmethod
    def compute_iou(cls, pts_a: np.ndarray, pts_b: np.ndarray) -> float:
        """Compute standard 2D Intersection over Union between two 4-point boxes."""
        ax1, ay1, ax2, ay2 = cls.get_axis_aligned_bbox(pts_a)
        bx1, by1, bx2, by2 = cls.get_axis_aligned_bbox(pts_b)

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union_area = area_a + area_b - inter_area
        if union_area <= 0.0:
            return 0.0
        return inter_area / union_area

    def cluster_frame_boxes(
        self,
        frame_detections: Sequence[tuple[int, float, list[np.ndarray], list[np.ndarray]]],
    ) -> list[BoxTrack]:
        """Cluster sequential frame detections into persistent tracks."""
        tracks: list[BoxTrack] = []

        for frame_idx, t_sec, boxes, crops in frame_detections:
            matched_tracks: set[int] = set()

            for box, crop in zip(boxes, crops, strict=False):
                sharpness = self.compute_sharpness(crop)
                det = DetectedBox(
                    frame_idx=frame_idx,
                    timestamp_s=t_sec,
                    box=box,
                    crop=crop,
                    sharpness=sharpness,
                )

                best_track: BoxTrack | None = None
                best_iou = -1.0

                for trk in tracks:
                    if trk.track_id in matched_tracks:
                        continue
                    last_box = trk.boxes[-1]
                    if (frame_idx - last_box.frame_idx) > self.max_frame_gap:
                        continue
                    iou = self.compute_iou(box, last_box.box)
                    if iou >= self.iou_threshold and iou > best_iou:
                        best_iou = iou
                        best_track = trk

                if best_track is not None:
                    best_track.add_box(det)
                    matched_tracks.add(best_track.track_id)
                else:
                    new_track = BoxTrack(track_id=self._next_track_id, boxes=[det], best_box=det)
                    self._next_track_id += 1
                    tracks.append(new_track)
                    matched_tracks.add(new_track.track_id)

        return tracks
