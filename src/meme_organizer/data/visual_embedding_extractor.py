"""Visual modality embedding extractor using frozen DINOv2-small."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class VisualEmbeddingExtractor:
    """Extracts L2-normalized visual embeddings from images and video keyframes."""

    def __init__(
        self,
        silver_dir: Path = Path("data/silver"),
        model_name: str = "facebook/dinov2-small",
        model_id: str = "dinov2-small",
        video_frames: int = 3,
    ) -> None:
        self._silver_dir = silver_dir
        self._model_name = model_name
        self._model_id = model_id
        self._video_frames = video_frames
        self._processor: Any = None
        self._model: Any = None

    @property
    def modality(self) -> str:
        """Modality name."""
        return "visual"

    @property
    def model_id(self) -> str:
        """Encoder identifier."""
        return self._model_id

    def _get_model(self) -> tuple[Any, Any]:
        if self._model is None:
            self._processor = AutoImageProcessor.from_pretrained(self._model_name)
            self._model = AutoModel.from_pretrained(self._model_name)
            self._model.eval()
        return self._processor, self._model

    def extract(self, records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        """Extract visual embeddings for a batch of image/video records."""
        if not records:
            return {}
        results: dict[str, np.ndarray] = {}
        for rec in records:
            file_hash = str(rec["file_hash"])
            media_path = self._silver_dir / str(rec["silver_filename"])
            if not media_path.is_file():
                continue
            frames = self._load_frames(media_path, str(rec.get("media_type", "image")))
            if not frames:
                continue
            results[file_hash] = self._encode_frames(frames)
        return results

    def _load_frames(self, path: Path, media_type: str) -> list[Image.Image]:
        if media_type != "video":
            try:
                with Image.open(path) as img:
                    return [img.convert("RGB")]
            except OSError:
                return []

        cap = cv2.VideoCapture(str(path))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                return []
            indices = np.linspace(0, max(0, total - 1), num=min(self._video_frames, total), dtype=int)
            frames: list[Image.Image] = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(rgb))
            return frames
        finally:
            cap.release()

    def _encode_frames(self, frames: list[Image.Image]) -> np.ndarray:
        processor, model = self._get_model()
        inputs = processor(images=frames, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            cls_vecs = outputs.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
        mean_vec = np.mean(cls_vecs, axis=0)
        norm = float(np.linalg.norm(mean_vec))
        return mean_vec / norm if norm > 0.0 else mean_vec
