"""DBNet text detector wrapper for RapidOCR detection models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2

from meme_organizer.extraction.ocr.detectors.base_text_detector import BaseTextDetector

if TYPE_CHECKING:
    import numpy as np


class DbNetTextDetector(BaseTextDetector):
    """DBNet text detector supporting PP-OCRv3 and PP-OCRv4 ONNX models."""

    def __init__(
        self,
        model_path: str | None = None,
        max_det_side: int = 640,
    ) -> None:
        """Initialize detector with optional custom model path and downscaling limit."""
        from rapidocr_onnxruntime import RapidOCR

        self.max_det_side = max_det_side
        self.model_path = model_path
        if model_path:
            self._engine = RapidOCR(det_model_path=model_path)
        else:
            self._engine = RapidOCR()

    def detect(self, frame: np.ndarray) -> list[np.ndarray]:
        """Detect text boxes with aspect-ratio preserving downscaling to max_det_side."""
        h, w = frame.shape[:2]
        max_dim = max(h, w)
        if self.max_det_side > 0 and max_dim > self.max_det_side:
            scale = self.max_det_side / float(max_dim)
            scaled_w = round(w * scale)
            scaled_h = round(h * scale)
            det_img = cv2.resize(frame, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
            boxes, _ = self._engine.text_det(det_img)
            if boxes is None or len(boxes) == 0:
                return []
            inv_scale = 1.0 / scale
            rescaled_boxes: list[np.ndarray] = [b * inv_scale for b in boxes]
            return rescaled_boxes

        boxes, _ = self._engine.text_det(frame)
        return list(boxes) if boxes is not None and len(boxes) > 0 else []
