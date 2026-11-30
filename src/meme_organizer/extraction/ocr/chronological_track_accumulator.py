"""Chronological text track accumulation and karaoke substring alignment for video OCR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass
class TimestampedText:
    """Recognized text line with temporal appearance boundary and spatial location."""

    text: str
    t_start: float
    t_end: float
    confidence: float
    bbox: np.ndarray | None = None


class ChronologicalTrackAccumulator:
    """Accumulates recognized video text lines into chronologically ordered speech fragments."""

    def __init__(self, time_window_s: float = 1.5, similarity_threshold: float = 0.6) -> None:
        """Initialize accumulator with temporal absorption window and similarity threshold."""
        self.time_window_s = time_window_s
        self.similarity_threshold = similarity_threshold

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().strip().split())

    @classmethod
    def _is_substring_or_extension(cls, shorter: str, longer: str) -> bool:
        norm_s = cls._normalize(shorter)
        norm_l = cls._normalize(longer)
        if not norm_s or not norm_l:
            return False
        if norm_s in norm_l:
            return True
        # Check token-level containment
        words_s = set(norm_s.split())
        words_l = set(norm_l.split())
        if words_s.issubset(words_l):
            return True
        # Fuzzy match for OCR jitter if lengths are similar
        if len(norm_s) > 4 and len(norm_l) > 4 and abs(len(norm_s) - len(norm_l)) <= 2:
            import difflib
            ratio = difflib.SequenceMatcher(None, norm_s, norm_l).ratio()
            return ratio >= 0.82
        return False

    def assemble(self, events: list[TimestampedText]) -> list[str]:
        """Merge cumulative/karaoke expansions and return chronologically ordered lines."""
        if not events:
            return []

        # Sort purely by chronological first-appearance
        sorted_events = sorted(events, key=lambda e: e.t_start)
        merged: list[TimestampedText] = []

        for ev in sorted_events:
            norm_ev = self._normalize(ev.text)
            if not norm_ev:
                continue

            absorbed = False
            # Check backwards across active temporal window
            for idx in range(len(merged) - 1, -1, -1):
                prev = merged[idx]
                if (ev.t_start - prev.t_start) > self.time_window_s:
                    break

                norm_prev = self._normalize(prev.text)
                # Case 1: Identical repeated text within window (deduplication)
                if norm_ev == norm_prev:
                    prev.t_end = max(prev.t_end, ev.t_end)
                    absorbed = True
                    break

                # Case 2: New event is a cumulative expansion of previous (e.g. 'МЫ' -> 'МЫ ОДИН человек')
                if self._is_substring_or_extension(prev.text, ev.text):
                    prev.text = ev.text
                    prev.t_end = max(prev.t_end, ev.t_end)
                    prev.confidence = max(prev.confidence, ev.confidence)
                    absorbed = True
                    break

                # Case 3: New event is a partial trailing fade-out of previous
                if self._is_substring_or_extension(ev.text, prev.text):
                    prev.t_end = max(prev.t_end, ev.t_end)
                    absorbed = True
                    break

            if not absorbed:
                merged.append(
                    TimestampedText(
                        text=ev.text,
                        t_start=ev.t_start,
                        t_end=ev.t_end,
                        confidence=ev.confidence,
                        bbox=ev.bbox,
                    )
                )

        # Final pass: deduplicate identical consecutive phrases and return clean strings
        result: list[str] = []
        last_norm = ""
        for item in merged:
            norm = self._normalize(item.text)
            if norm and norm != last_norm:
                result.append(item.text)
                last_norm = norm

        return result
