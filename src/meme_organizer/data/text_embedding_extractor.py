"""Text modality embedding extractor using SentenceTransformer."""

from __future__ import annotations

from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


class TextEmbeddingExtractor:
    """Extracts L2-normalized text embeddings from meme text fields."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        model_id: str = "multilingual-e5-small",
        passage_prefix: str = "passage: ",
    ) -> None:
        self._model_name = model_name
        self._model_id = model_id
        self._passage_prefix = passage_prefix
        self._encoder: SentenceTransformer | None = None

    @property
    def modality(self) -> str:
        """Modality name."""
        return "text"

    @property
    def model_id(self) -> str:
        """Encoder identifier."""
        return self._model_id

    def _get_encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            self._encoder = SentenceTransformer(self._model_name)
        return self._encoder

    def extract(self, records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        """Encode combined text fields for each record."""
        if not records:
            return {}
        texts = [self._format_record(r) for r in records]
        embeddings = self._get_encoder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return {
            str(r["file_hash"]): np.asarray(vec, dtype=np.float32)
            for r, vec in zip(records, embeddings, strict=True)
        }

    def _format_record(self, record: dict[str, Any]) -> str:
        parts = [
            str(record.get("user_caption", "")).strip(),
            str(record.get("transcript_or_text", "")).strip(),
            " ".join(str(t) for t in record.get("tags", [])),
        ]
        body = " | ".join(p for p in parts if p)
        return f"{self._passage_prefix}{body}"
