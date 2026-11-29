"""Abstract base class for OCR text detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


class BaseTextDetector(ABC):
    """Abstract contract for text detection on image frames."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[np.ndarray]:
        """Detect text regions in an image frame and return 4-point polygon coordinates."""
        raise NotImplementedError
