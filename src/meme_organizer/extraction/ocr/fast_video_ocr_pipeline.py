"""Fast video OCR pipeline integrating detection, spatial tracking, deduplication, and recognition."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from meme_organizer.extraction.ocr.base_ocr_extractor import OcrResult
from meme_organizer.extraction.ocr.box_tracker import BoxTracker
from meme_organizer.extraction.ocr.chronological_track_accumulator import (
    ChronologicalTrackAccumulator,
    TimestampedText,
)
from meme_organizer.extraction.ocr.crop_deduplicator import (
    BaseCropDeduplicator,
    BinaryHashCropDeduplicator,
    EmbeddingCropDeduplicator,
)
from meme_organizer.extraction.ocr.detectors.dbnet_text_detector import DbNetTextDetector
from meme_organizer.extraction.ocr.detectors.yolo_text_detector import YoloTextDetector
from meme_organizer.extraction.ocr.spatial_line_clusterer import SpatialLineClusterer

if TYPE_CHECKING:
    from pathlib import Path

    from meme_organizer.extraction.ocr.detectors.base_text_detector import BaseTextDetector

DedupStrategy = Literal["none", "iou_only", "binary_hash", "embedding"]
DetectorType = Literal["dbnet", "yolo"]


class FastVideoOcrPipeline:
    """Orchestrates video frame sampling, text detection, tracking, deduplication, and recognition."""

    def __init__(
        self,
        strategy: DedupStrategy = "binary_hash",
        sample_fps: float = 1.0,
        iou_threshold: float = 0.70,
        rec_model_path: str = "models/ocr/cyrillic_ppocrv5/inference.onnx",
        rec_keys_path: str = "models/ocr/cyrillic_ppocrv5/dict.txt",
        min_confidence: float = 0.5,
        max_det_side: int = 640,
        motion_threshold: float = 0.0,
        detector_type: DetectorType = "dbnet",
        det_model_path: str | None = None,
        time_window_s: float = 1.5,
    ) -> None:
        """Initialize pipeline with deduplication strategy, sampling rate, downscaling, and detector."""
        from rapidocr_onnxruntime import RapidOCR

        self.strategy = strategy
        self.sample_fps = sample_fps
        self.min_confidence = min_confidence
        self.max_det_side = max_det_side
        self.motion_threshold = motion_threshold
        self.rec_model_path = rec_model_path
        self.rec_keys_path = rec_keys_path
        self.detector_type = detector_type
        self.det_model_path = det_model_path
        self.time_window_s = time_window_s
        self.tracker = BoxTracker(iou_threshold=iou_threshold)
        self.accumulator = ChronologicalTrackAccumulator(time_window_s=time_window_s)
        self.clusterer = SpatialLineClusterer()
        self.engine = RapidOCR(rec_model_path=rec_model_path, rec_keys_path=rec_keys_path, use_cls=False)

        self.detector: BaseTextDetector
        if detector_type == "yolo":
            yolo_path = det_model_path or "models/ocr/detectors/yolo11n-text.onnx"
            self.detector = YoloTextDetector(model_path=yolo_path)
        else:
            self.detector = DbNetTextDetector(model_path=det_model_path, max_det_side=max_det_side)

        self.deduplicator: BaseCropDeduplicator | None = None
        if strategy == "binary_hash":
            self.deduplicator = BinaryHashCropDeduplicator()
        elif strategy == "embedding":
            session = self.engine.text_rec.session
            self.deduplicator = EmbeddingCropDeduplicator(session)

    @staticmethod
    def _extract_crop(img: np.ndarray, points: np.ndarray) -> np.ndarray:
        crop_w = int(
            max(
                np.linalg.norm(points[0] - points[1]),
                np.linalg.norm(points[2] - points[3]),
            )
        )
        crop_h = int(
            max(
                np.linalg.norm(points[0] - points[3]),
                np.linalg.norm(points[1] - points[2]),
            )
        )
        if crop_w <= 0 or crop_h <= 0:
            return np.zeros((10, 10, 3), dtype=np.uint8)

        # Expand small narrow vertical boxes to square (1:1 with Android YoloOcrEngine)
        if crop_h <= 0.10 * img.shape[0] and crop_h / max(crop_w, 1) >= 1.5:
            pad_x = (crop_h - crop_w) / 2.0
            points = points.astype(np.float32).copy()
            points[0][0] -= pad_x
            points[3][0] -= pad_x
            points[1][0] += pad_x
            points[2][0] += pad_x
            crop_w = crop_h

        pts_std = np.array(
            [[0, 0], [crop_w, 0], [crop_w, crop_h], [0, crop_h]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(points.astype(np.float32), pts_std)
        dst = cv2.warpPerspective(
            img,
            matrix,
            (crop_w, crop_h),
            borderMode=cv2.BORDER_REPLICATE,
            flags=cv2.INTER_CUBIC,
        )
        if dst.shape[0] * 1.0 / max(dst.shape[1], 1) >= 1.5:
            dst = np.rot90(dst)
        return dst

    def _detect_boxes(self, frame: np.ndarray) -> list[np.ndarray]:
        """Delegate text detection to configured detector instance."""
        return self.detector.detect(frame)

    def sample_video_frames(self, media_path: Path) -> list[tuple[int, float, np.ndarray]]:
        """Sample BGR frames matching target FPS using fast sequential decode."""
        cap = cv2.VideoCapture(str(media_path))
        if not cap.isOpened():
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        native_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        if total_frames <= 0:
            cap.release()
            return []

        step = max(1, round(native_fps / self.sample_fps))
        frame_list: list[tuple[int, float, np.ndarray]] = []

        curr_idx = 0
        while curr_idx < total_frames:
            if curr_idx % step == 0:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                t_sec = curr_idx / native_fps
                frame_list.append((curr_idx, t_sec, frame))
            else:
                ok = cap.grab()
                if not ok:
                    break
            curr_idx += 1

        cap.release()
        return frame_list

    def _detect_motion_and_boxes(
        self, frames: list[tuple[int, float, np.ndarray]]
    ) -> tuple[list[tuple[int, float, list[np.ndarray], list[np.ndarray]]], int, int]:
        """Run motion-gated box detection and crop extraction across frames."""
        frame_detections: list[tuple[int, float, list[np.ndarray], list[np.ndarray]]] = []
        raw_crops_count = 0
        prev_tiny_gray: np.ndarray | None = None
        prev_boxes: list[np.ndarray] = []
        motion_skips = 0

        for f_idx, t_sec, frame in frames:
            tiny_gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
            should_detect = True
            if self.motion_threshold > 0.0 and prev_tiny_gray is not None and prev_boxes:
                mean_diff = float(np.mean(cv2.absdiff(tiny_gray, prev_tiny_gray)))
                if mean_diff < self.motion_threshold:
                    should_detect = False
                    box_list = prev_boxes
                    motion_skips += 1

            if should_detect:
                raw_box_list = self._detect_boxes(frame)
                box_list = self.clusterer.cluster_and_merge(raw_box_list)
                prev_boxes = box_list

            prev_tiny_gray = tiny_gray
            if not box_list:
                frame_detections.append((f_idx, t_sec, [], []))
                continue

            crops = [self._extract_crop(frame, b) for b in box_list]
            raw_crops_count += len(crops)
            frame_detections.append((f_idx, t_sec, box_list, crops))

        return frame_detections, raw_crops_count, motion_skips

    def _deduplicate_tracks(
        self, frame_detections: list[tuple[int, float, list[np.ndarray], list[np.ndarray]]]
    ) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """Cluster spatial tracks across frames and deduplicate identical visual text."""
        if self.strategy == "none":
            return [
                (t_sec, box, crop)
                for _, t_sec, boxes, crops in frame_detections
                for box, crop in zip(boxes, crops, strict=False)
            ]

        tracks = self.tracker.cluster_frame_boxes(frame_detections)
        # Sort tracks by chronological first appearance and vertical position
        sorted_tracks = sorted(
            tracks,
            key=lambda t: (round(t.boxes[0].timestamp_s, 2), t.best_box.box[0][1]),
        )

        candidate_crops = [trk.best_box.crop for trk in sorted_tracks]
        if self.deduplicator is not None and candidate_crops:
            unique_indices = self.deduplicator.deduplicate(candidate_crops)
            return [
                (
                    sorted_tracks[i].boxes[0].timestamp_s,
                    sorted_tracks[i].best_box.box,
                    candidate_crops[i],
                )
                for i in unique_indices
            ]

        return [
            (trk.boxes[0].timestamp_s, trk.best_box.box, trk.best_box.crop)
            for trk in sorted_tracks
        ]

    def process_video(self, media_path: Path) -> tuple[OcrResult, dict[str, float]]:
        """Process video and return OCR text alongside fine-grained stage timings."""
        t_start = time.perf_counter()

        t_sample_start = time.perf_counter()
        frames = self.sample_video_frames(media_path)
        sample_ms = (time.perf_counter() - t_sample_start) * 1000.0

        if not frames:
            empty_res = OcrResult(text="", lines=[], confidences=[], latency_ms=sample_ms)
            return empty_res, {
                "sample_ms": sample_ms,
                "det_ms": 0.0,
                "dedup_ms": 0.0,
                "rec_ms": 0.0,
                "total_ms": sample_ms,
                "raw_crops": 0.0,
                "dedup_crops": 0.0,
                "motion_skips": 0.0,
                "total_frames": 0.0,
            }

        t_det_start = time.perf_counter()
        frame_detections, raw_crops_count, motion_skips = self._detect_motion_and_boxes(frames)
        det_ms = (time.perf_counter() - t_det_start) * 1000.0

        t_dedup_start = time.perf_counter()
        candidate_items = self._deduplicate_tracks(frame_detections)
        dedup_ms = (time.perf_counter() - t_dedup_start) * 1000.0

        t_rec_start = time.perf_counter()
        events: list[TimestampedText] = []
        confs: list[float] = []

        if candidate_items:
            candidate_crops = [item[2] for item in candidate_items]
            rec_results, _ = self.engine.text_rec(candidate_crops)
            for (t_start_s, box, _), (text, conf) in zip(candidate_items, rec_results, strict=False):
                clean_text = str(text).strip()
                if clean_text and conf >= self.min_confidence:
                    events.append(
                        TimestampedText(
                            text=clean_text,
                            t_start=t_start_s,
                            t_end=t_start_s,
                            confidence=float(conf),
                            bbox=box,
                        )
                    )
                    confs.append(float(conf))

        assembled_lines = self.accumulator.assemble(events)
        rec_ms = (time.perf_counter() - t_rec_start) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        ocr_result = OcrResult(
            text=" ".join(assembled_lines),
            lines=assembled_lines,
            confidences=confs,
            latency_ms=total_ms,
        )

        metrics = {
            "sample_ms": sample_ms,
            "det_ms": det_ms,
            "dedup_ms": dedup_ms,
            "rec_ms": rec_ms,
            "total_ms": total_ms,
            "raw_crops": float(raw_crops_count),
            "dedup_crops": float(len(candidate_items)),
            "motion_skips": float(motion_skips),
            "total_frames": float(len(frames)),
        }
        return ocr_result, metrics
