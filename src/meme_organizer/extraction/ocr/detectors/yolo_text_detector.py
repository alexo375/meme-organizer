"""Single-shot YOLO text detector using ONNX Runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from meme_organizer.extraction.ocr.detectors.base_text_detector import BaseTextDetector


class YoloTextDetector(BaseTextDetector):
    """Fast single-shot text detector running YOLO models via ONNX Runtime."""

    def __init__(
        self,
        model_path: str = "models/ocr/detectors/yolo11n-text.onnx",
        conf_threshold: float = 0.30,
        nms_threshold: float = 0.45,
        input_size: int = 640,
        merge_lines: bool = True,
        max_x_gap_ratio: float = 2.0,
    ) -> None:
        """Initialize ONNX inference session and detection parameters."""
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self.merge_lines = merge_lines
        self.max_x_gap_ratio = max_x_gap_ratio

        resolved_path = Path(model_path)
        if not resolved_path.exists():
            msg = f"YOLO ONNX model not found at {model_path}"
            raise FileNotFoundError(msg)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(resolved_path), sess_options=opts)
        self._input_name = self._session.get_inputs()[0].name

    def _merge_boxes_to_lines(self, boxes: list[list[float]]) -> list[list[float]]:
        """Group word boxes sharing horizontal baseline and merge neighboring words into lines."""
        if not boxes:
            return []

        sorted_boxes = sorted(boxes, key=lambda b: (b[1] + b[3]) / 2.0)
        lines: list[dict[str, Any]] = []

        for b in sorted_boxes:
            h = max(1.0, b[3] - b[1])
            yc = (b[1] + b[3]) / 2.0
            placed = False
            for line in lines:
                line_yc = (line["y1"] + line["y2"]) / 2.0
                line_h = max(1.0, line["y2"] - line["y1"])
                if abs(yc - line_yc) < 0.6 * min(h, line_h):
                    line["boxes"].append(b)
                    line["y1"] = min(line["y1"], b[1])
                    line["y2"] = max(line["y2"], b[3])
                    placed = True
                    break
            if not placed:
                lines.append({"y1": b[1], "y2": b[3], "boxes": [b]})

        merged_lines: list[list[float]] = []
        for line in lines:
            line_boxes = sorted(line["boxes"], key=lambda b: b[0])
            current_cluster = [line_boxes[0]]
            for b in line_boxes[1:]:
                prev = current_cluster[-1]
                h = max(1.0, prev[3] - prev[1])
                gap = b[0] - prev[2]
                if gap < self.max_x_gap_ratio * h:
                    current_cluster.append(b)
                else:
                    x1 = min(c[0] for c in current_cluster)
                    y1 = min(c[1] for c in current_cluster)
                    x2 = max(c[2] for c in current_cluster)
                    y2 = max(c[3] for c in current_cluster)
                    merged_lines.append([x1, y1, x2, y2])
                    current_cluster = [b]
            if current_cluster:
                x1 = min(c[0] for c in current_cluster)
                y1 = min(c[1] for c in current_cluster)
                x2 = max(c[2] for c in current_cluster)
                y2 = max(c[3] for c in current_cluster)
                merged_lines.append([x1, y1, x2, y2])

        return merged_lines

    def detect(self, frame: np.ndarray) -> list[np.ndarray]:
        """Detect text boxes in image frame and return 4-point polygon coordinates."""
        orig_h, orig_w = frame.shape[:2]
        if orig_h <= 0 or orig_w <= 0:
            return []

        resized = cv2.resize(frame, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        outputs = self._session.run(None, {self._input_name: blob})
        preds = outputs[0][0].T  # Shape: (num_anchors, 5)

        raw_boxes: list[list[float]] = []
        for p in preds:
            conf = float(p[4])
            if conf >= self.conf_threshold:
                xc, yc, w, h = p[:4]
                x1 = (xc - w / 2.0) * (orig_w / float(self.input_size))
                y1 = (yc - h / 2.0) * (orig_h / float(self.input_size))
                x2 = (xc + w / 2.0) * (orig_w / float(self.input_size))
                y2 = (yc + h / 2.0) * (orig_h / float(self.input_size))
                x1_clamped = max(0.0, min(float(orig_w), x1))
                y1_clamped = max(0.0, min(float(orig_h), y1))
                x2_clamped = max(0.0, min(float(orig_w), x2))
                y2_clamped = max(0.0, min(float(orig_h), y2))
                if (x2_clamped - x1_clamped) > 3 and (y2_clamped - y1_clamped) > 3:
                    raw_boxes.append([x1_clamped, y1_clamped, x2_clamped, y2_clamped, conf])

        if not raw_boxes:
            return []

        cv_bboxes = [[int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1])] for b in raw_boxes]
        scores = [b[4] for b in raw_boxes]
        indices = cv2.dnn.NMSBoxes(cv_bboxes, scores, self.conf_threshold, self.nms_threshold)

        nms_boxes = [raw_boxes[int(idx)] for idx in indices]

        if self.merge_lines:
            nms_boxes = self._merge_boxes_to_lines(nms_boxes)

        # Sort lines from top to bottom, and left to right within line
        nms_boxes.sort(key=lambda b: ((b[1] + b[3]) / 2.0, b[0]))

        polygons: list[np.ndarray] = []
        for b in nms_boxes:
            poly = np.array(
                [
                    [b[0], b[1]],
                    [b[2], b[1]],
                    [b[2], b[3]],
                    [b[0], b[3]],
                ],
                dtype=np.float32,
            )
            polygons.append(poly)

        return polygons
