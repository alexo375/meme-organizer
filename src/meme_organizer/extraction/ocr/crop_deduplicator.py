"""Crop deduplicators implementing perceptual glyph hashing and deep feature embeddings."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence



class BaseCropDeduplicator(ABC):
    """Abstract contract for text crop deduplication."""

    @abstractmethod
    def deduplicate(self, crops: Sequence[np.ndarray]) -> list[int]:
        """Return indices of unique representative crops from input sequence."""


class BinaryHashCropDeduplicator(BaseCropDeduplicator):
    """Zero-ML deduplicator using adaptive binarization of text glyphs and dHash."""

    def __init__(self, hash_size: int = 8, max_hamming_dist: int = 4) -> None:
        """Initialize hash size and maximum Hamming distance for duplicate declaration."""
        self.hash_size = hash_size
        self.max_hamming_dist = max_hamming_dist

    def compute_hash(self, crop: np.ndarray) -> int:
        """Compute background-invariant difference hash over Otsu binarized glyphs."""
        if crop.size == 0:
            return 0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        resized = cv2.resize(
            binary,
            (self.hash_size + 1, self.hash_size),
            interpolation=cv2.INTER_AREA,
        )
        diff = resized[:, 1:] > resized[:, :-1]
        val = 0
        for bit in diff.flatten():
            val = (val << 1) | int(bit)
        return val

    def deduplicate(self, crops: Sequence[np.ndarray]) -> list[int]:
        """Cluster crops by Hamming distance and return representative indices."""
        unique_indices: list[int] = []
        known_hashes: list[int] = []

        for idx, crop in enumerate(crops):
            h_val = self.compute_hash(crop)
            is_dup = False
            for existing in known_hashes:
                hamming_dist = bin(h_val ^ existing).count("1")
                if hamming_dist <= self.max_hamming_dist:
                    is_dup = True
                    break
            if not is_dup:
                unique_indices.append(idx)
                known_hashes.append(h_val)

        return unique_indices


class EmbeddingCropDeduplicator(BaseCropDeduplicator):
    """Deduplicator using pooled features from PP-OCRv5 recognition ONNX model."""

    def __init__(
        self,
        rec_session: Any,
        similarity_threshold: float = 0.90,
    ) -> None:
        """Initialize session reference and cosine similarity duplicate threshold."""
        self.session = rec_session
        self.similarity_threshold = similarity_threshold
        if hasattr(rec_session, "get_inputs"):
            self.input_name = rec_session.get_inputs()[0].name
        elif hasattr(rec_session, "session") and hasattr(rec_session.session, "get_inputs"):
            self.input_name = rec_session.session.get_inputs()[0].name
        elif hasattr(rec_session, "get_input_names"):
            self.input_name = rec_session.get_input_names()[0]
        else:
            self.input_name = "x"

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        """Resize and normalize crop to expected PP-OCR input shape [1, 3, 48, W]."""
        h, w = crop.shape[:2]
        target_h = 48
        target_w = max(int(w * (target_h / max(h, 1))), 16)
        resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        norm = resized.astype(np.float32) / 255.0
        norm = (norm - 0.5) / 0.5
        norm = np.transpose(norm, (2, 0, 1))
        return np.expand_dims(norm, axis=0)

    def extract_embedding(self, crop: np.ndarray) -> np.ndarray:
        """Extract L2-normalized pooled embedding vector from recognition model."""
        if crop.size == 0:
            return np.zeros(852, dtype=np.float32)
        blob = self._preprocess(crop)
        if (callable(self.session) and not hasattr(self.session, "run")) or hasattr(self.session, "session"):
            preds = self.session(blob)[0]
        else:
            preds = self.session.run(None, {self.input_name: blob})[0]

        pooled = np.mean(preds, axis=1).squeeze(axis=0)
        norm = float(np.linalg.norm(pooled))
        return pooled / norm if norm > 1e-9 else pooled

    def deduplicate(self, crops: Sequence[np.ndarray]) -> list[int]:
        """Cluster crops by cosine similarity and return representative indices."""
        unique_indices: list[int] = []
        known_embeddings: list[np.ndarray] = []

        for idx, crop in enumerate(crops):
            emb = self.extract_embedding(crop)
            is_dup = False
            for existing in known_embeddings:
                sim = float(np.dot(emb, existing))
                if sim >= self.similarity_threshold:
                    is_dup = True
                    break
            if not is_dup:
                unique_indices.append(idx)
                known_embeddings.append(emb)

        return unique_indices
