"""ASR modality embedding extractor using SherpaOnnxAsrExtractor + TextEmbeddingExtractor."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from meme_organizer.data.text_embedding_extractor import TextEmbeddingExtractor
from meme_organizer.extraction.asr.sherpa_onnx_asr_extractor import SherpaOnnxAsrExtractor
from meme_organizer.extraction.audio.audio_extractor import AudioExtractor

if TYPE_CHECKING:
    import numpy as np


class AsrEmbeddingExtractor:
    """Runs GigaAM-v3 ASR on video files and encodes extracted speech text."""

    def __init__(
        self,
        silver_dir: Path = Path("data/silver"),
        text_encoder: TextEmbeddingExtractor | None = None,
    ) -> None:
        self._silver_dir = silver_dir
        self._text_encoder = text_encoder or TextEmbeddingExtractor()
        self._asr: SherpaOnnxAsrExtractor | None = None

    @property
    def modality(self) -> str:
        """Modality name."""
        return "asr"

    @property
    def model_id(self) -> str:
        """Encoder identifier."""
        return "gigaam-v3-e5-small"

    def _get_asr(self) -> SherpaOnnxAsrExtractor:
        if self._asr is None:
            self._asr = SherpaOnnxAsrExtractor(
                model_type="nemo_ctc",
                nemo_ctc_path=Path("models/asr/gigaam-v3-e2e-ctc/model.int8.onnx"),
                tokens_path=Path("models/asr/gigaam-v3-e2e-ctc/tokens.txt"),
            )
        return self._asr

    def extract(self, records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        """Extract ASR transcript from video files and encode into L2-normalized vectors."""
        if not records:
            return {}
        asr = self._get_asr()
        audio_extractor = AudioExtractor()
        encoded_records: list[dict[str, Any]] = []
        for rec in records:
            media_path = self._silver_dir / str(rec["silver_filename"])
            is_video = rec.get("media_type") == "video"
            if is_video and media_path.is_file():
                audio = audio_extractor.extract(media_path)
                text = asr.transcribe(audio).text if audio is not None and audio.size > 0 else ""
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
