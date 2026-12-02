"""Chronological text track accumulation and karaoke substring alignment for video OCR."""

from __future__ import annotations

import difflib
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

    def __init__(
        self,
        time_window_s: float = 1.5,
        fuzzy_threshold: float = 0.82,
    ) -> None:
        """Initialize accumulator with active track window in seconds and fuzzy match threshold."""
        self.time_window_s = time_window_s
        self.fuzzy_threshold = fuzzy_threshold

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().strip().split())

    @staticmethod
    def _is_containment(norm_shorter: str, norm_longer: str) -> bool:
        if not norm_shorter or not norm_longer or len(norm_shorter) > len(norm_longer):
            return False
        if norm_shorter in norm_longer:
            return True
        words_s = set(norm_shorter.split())
        words_l = set(norm_longer.split())
        return bool(words_s and words_s.issubset(words_l))

    def _is_fuzzy_match(self, norm_a: str, norm_b: str) -> bool:
        if len(norm_a) <= 4 or len(norm_b) <= 4:
            return False
        if abs(len(norm_a) - len(norm_b)) > 2:
            return False
        ratio = difflib.SequenceMatcher(None, norm_a, norm_b).ratio()
        return ratio >= self.fuzzy_threshold

    @staticmethod
    def _extend_track(track: TimestampedText, candidate: TimestampedText, new_text: str) -> None:
        track.text = new_text
        track.t_end = max(track.t_end, candidate.t_end)
        track.confidence = max(track.confidence, candidate.confidence)

    def _try_absorb(self, prev: TimestampedText, norm_prev: str, ev: TimestampedText, norm_ev: str) -> bool:
        """Merge candidate event into active track when matching or extending; returns whether absorbed."""
        if norm_ev == norm_prev:
            winner = ev.text if ev.confidence > prev.confidence else prev.text
            self._extend_track(prev, ev, winner)
            return True

        # Extension or partial fade-out: always keep the longer complete form.
        if self._is_containment(norm_prev, norm_ev) and not self._is_containment(norm_ev, norm_prev):
            self._extend_track(prev, ev, ev.text)
            return True
        if self._is_containment(norm_ev, norm_prev):
            winner = ev.text if (len(norm_ev) == len(norm_prev) and ev.confidence > prev.confidence) else prev.text
            self._extend_track(prev, ev, winner)
            return True

        # Minor OCR jitter: preserve the reading with higher recognition confidence.
        if self._is_fuzzy_match(norm_prev, norm_ev):
            ev_wins = ev.confidence > prev.confidence or (
                ev.confidence == prev.confidence and len(norm_ev) > len(norm_prev)
            )
            winner = ev.text if ev_wins else prev.text
            self._extend_track(prev, ev, winner)
            return True

        return False

    def assemble(self, events: list[TimestampedText]) -> list[str]:
        """Merge karaoke extensions and fuzzy duplicates, returning chronologically ordered lines."""
        if not events:
            return []

        sorted_events = sorted(events, key=lambda e: e.t_start)
        merged: list[TimestampedText] = []

        for ev in sorted_events:
            norm_ev = self._normalize(ev.text)
            if not norm_ev:
                continue

            absorbed = False
            for idx in range(len(merged) - 1, -1, -1):
                prev = merged[idx]
                # Active window is anchored to track t_start; older tracks are closed.
                if (ev.t_start - prev.t_start) > self.time_window_s:
                    break
                if self._try_absorb(prev, self._normalize(prev.text), ev, norm_ev):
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

        result: list[str] = []
        last_norm = ""
        for item in merged:
            norm = self._normalize(item.text)
            if norm and norm != last_norm:
                result.append(item.text)
                last_norm = norm

        return result
