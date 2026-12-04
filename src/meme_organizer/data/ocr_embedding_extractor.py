"""OCR modality embedding extractor using FastVideoOcrPipeline + TextEmbeddingExtractor."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from meme_organizer.data.text_embedding_extractor import TextEmbeddingExtractor
from meme_organizer.extraction.ocr.fast_video_ocr_pipeline import FastVideoOcrPipeline

if TYPE_CHECKING:
    import numpy as np


class OcrEmbeddingExtractor:
    """Runs FastVideoOcrPipeline on media files and encodes extracted OCR text."""

    def __init__(
        self,
        silver_dir: Path = Path("data/silver"),
        text_encoder: TextEmbeddingExtractor | None = None,
    ) -> None:
        self._silver_dir = silver_dir
        self._text_encoder = text_encoder or TextEmbeddingExtractor()
        self._pipeline: FastVideoOcrPipeline | None = None

    @property
    def modality(self) -> str:
        """Modality name."""
        return "ocr"

    @property
    def model_id(self) -> str:
        """Encoder identifier."""
        return "yolo11n-ppocrv5-e5-small"

    def _get_pipeline(self) -> FastVideoOcrPipeline:
        if self._pipeline is None:
            self._pipeline = FastVideoOcrPipeline(
                detector_type="yolo",
                det_model_path="models/ocr/detectors/yolo11n-text.int8.onnx",
                rec_model_path="models/ocr/cyrillic_ppocrv5/inference.onnx",
                rec_keys_path="models/ocr/cyrillic_ppocrv5/dict.txt",
            )
        return self._pipeline

    def extract(self, records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        """Extract OCR text from each media file and encode into L2-normalized vectors."""
        if not records:
            return {}
        pipeline = self._get_pipeline()
        encoded_records: list[dict[str, Any]] = []
        for rec in records:
            media_path = self._silver_dir / str(rec["silver_filename"])
            if media_path.is_file():
                ocr_result, _ = pipeline.process_video(media_path)
                text = ocr_result.text
            else:
                text = ""
            encoded_records.append(
                {
                    "file_hash": rec["file_hash"],
                    "user_caption": "",
                    "transcript_or_text": text,
                    "tags": [],
                }
            )
        return self._text_encoder.extract(encoded_records)
