"""Protocol for pluggable modality embedding extractors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import numpy as np


class ModalityExtractor(Protocol):
    """Contract for extracting fixed-size embeddings from dataset records."""

    @property
    def modality(self) -> str:
        """Modality name, e.g. 'visual', 'text', or 'audio'."""
        ...

    @property
    def model_id(self) -> str:
        """Unique identifier of the encoder/model."""
        ...

    def extract(self, records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        """Compute embeddings keyed by file_hash for the given records."""
        ...
