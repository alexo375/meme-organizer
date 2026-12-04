"""Audio modality embedding extractor using frozen Audio Spectrogram Transformer (AST)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel

from meme_organizer.extraction.audio.audio_extractor import AudioExtractor


class AudioEmbeddingExtractor:
    """Extracts L2-normalized audio embeddings from video files using AST (AudioSet)."""

    def __init__(
        self,
        silver_dir: Path = Path("data/silver"),
        model_name: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
        model_id: str = "ast-audioset",
        sample_rate: int = 16000,
    ) -> None:
        self._silver_dir = silver_dir
        self._model_name = model_name
        self._model_id = model_id
        self._sample_rate = sample_rate
        self._audio_extractor = AudioExtractor(sample_rate=sample_rate)
        self._feature_extractor: Any = None
        self._model: Any = None

    @property
    def modality(self) -> str:
        """Modality name."""
        return "audio"

    @property
    def model_id(self) -> str:
        """Encoder identifier."""
        return self._model_id

    def _get_model(self) -> tuple[Any, Any]:
        if self._model is None:
            self._feature_extractor = AutoFeatureExtractor.from_pretrained(self._model_name)
            self._model = AutoModel.from_pretrained(self._model_name)
            self._model.eval()
        return self._feature_extractor, self._model

    def extract(self, records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        """Extract audio embeddings for video records with non-empty audio tracks."""
        if not records:
            return {}
        results: dict[str, np.ndarray] = {}
        for rec in records:
            if rec.get("media_type") != "video":
                continue
            media_path = self._silver_dir / str(rec["silver_filename"])
            if not media_path.is_file():
                continue
            pcm = self._audio_extractor.extract(media_path)
            if pcm.size == 0:
                continue
            results[str(rec["file_hash"])] = self._encode_pcm(pcm)
        return results

    def _encode_pcm(self, pcm: np.ndarray) -> np.ndarray:
        feature_extractor, model = self._get_model()
        inputs = feature_extractor(pcm, sampling_rate=self._sample_rate, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            vec = outputs.last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return np.asarray(vec / norm if norm > 0.0 else vec, dtype=np.float32)
