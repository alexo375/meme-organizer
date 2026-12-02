"""Unit tests for ChronologicalTrackAccumulator."""

from __future__ import annotations

from meme_organizer.extraction.ocr.chronological_track_accumulator import (
    ChronologicalTrackAccumulator,
    TimestampedText,
)


def test_empty_events() -> None:
    acc = ChronologicalTrackAccumulator()
    assert acc.assemble([]) == []


def test_karaoke_expansion_keeps_longer_phrase() -> None:
    acc = ChronologicalTrackAccumulator(time_window_s=1.5)
    events = [
        TimestampedText(text="мы", t_start=0.0, t_end=0.4, confidence=0.90),
        TimestampedText(text="мы один", t_start=0.5, t_end=0.9, confidence=0.92),
        TimestampedText(text="мы один человек", t_start=1.0, t_end=1.4, confidence=0.88),
    ]
    assert acc.assemble(events) == ["мы один человек"]


def test_fuzzy_ocr_jitter_selects_highest_confidence() -> None:
    acc = ChronologicalTrackAccumulator(time_window_s=1.5, fuzzy_threshold=0.82)

    low_then_high = [
        TimestampedText(text="привот мир", t_start=0.0, t_end=0.5, confidence=0.72),
        TimestampedText(text="привет мир", t_start=0.6, t_end=1.0, confidence=0.97),
    ]
    assert acc.assemble(low_then_high) == ["привет мир"]

    high_then_low = [
        TimestampedText(text="привет мир", t_start=0.0, t_end=0.5, confidence=0.97),
        TimestampedText(text="привот мир", t_start=0.6, t_end=1.0, confidence=0.72),
    ]
    assert acc.assemble(high_then_low) == ["привет мир"]


def test_track_closes_after_time_window() -> None:
    acc = ChronologicalTrackAccumulator(time_window_s=1.5, fuzzy_threshold=0.82)
    events = [
        TimestampedText(text="привет мир", t_start=0.0, t_end=0.5, confidence=0.95),
        TimestampedText(text="вторая строка", t_start=0.8, t_end=1.2, confidence=0.95),
        TimestampedText(text="привот мир", t_start=1.7, t_end=2.1, confidence=0.90),
    ]
    # Because t_start(1.7) - t_start(0.0) > 1.5s, track 0 is closed and does not absorb the jittered line.
    assert acc.assemble(events) == ["привет мир", "вторая строка", "привот мир"]
