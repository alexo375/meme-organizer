"""Unit tests for SmokePackVerifier parity checks."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from meme_organizer.export.bundle.smoke_pack_verifier import SmokePackVerifier
from meme_organizer.extraction.ocr.chronological_track_accumulator import (
    ChronologicalTrackAccumulator,
    TimestampedText,
)

if TYPE_CHECKING:
    from pathlib import Path


def _base_smoke_pack() -> dict[str, Any]:
    """Build a minimal valid smoke_test_pack.json payload for OCR parity tests."""
    acc_inputs = [
        TimestampedText(text="мы", t_start=0.0, t_end=0.3, confidence=0.90),
        TimestampedText(text="мы один человек", t_start=0.6, t_end=0.9, confidence=0.92),
    ]
    acc_expected = ChronologicalTrackAccumulator(time_window_s=1.5, fuzzy_threshold=0.82).assemble(acc_inputs)
    return {
        "ocr_tests": [
            {
                "scope": "spatial_line_clustering_merge",
                "input_word_boxes": [
                    {"x1": 10.0, "y1": 50.0, "x2": 60.0, "y2": 80.0, "score": 0.95},
                    {"x1": 70.0, "y1": 52.0, "x2": 130.0, "y2": 81.0, "score": 0.94},
                ],
                "expected_merged_lines": [
                    {"x1": 10.0, "y1": 50.0, "x2": 130.0, "y2": 81.0, "score": 0.95},
                ],
            },
            {
                "scope": "chronological_track_accumulation",
                "time_window_s": 1.5,
                "fuzzy_threshold": 0.82,
                "input_events": [
                    {"text": ev.text, "t_start": ev.t_start, "t_end": ev.t_end, "confidence": ev.confidence}
                    for ev in acc_inputs
                ],
                "expected_lines": acc_expected,
            },
        ],
    }


def test_smoke_pack_verifier_passes_valid_ocr_parity(tmp_path: Path) -> None:
    """Verify SmokePackVerifier passes when line clustering and tracking match."""
    (tmp_path / "smoke_test_pack.json").write_text(json.dumps(_base_smoke_pack()), encoding="utf-8")

    report = SmokePackVerifier(tmp_path).verify_all()
    assert "spatial_line_clustering_merge" in report.passed
    assert "chronological_track_accumulation" in report.passed


def test_smoke_pack_verifier_fails_on_clustering_mismatch(tmp_path: Path) -> None:
    """Verify SmokePackVerifier raises ValueError when merged line coordinates differ."""
    pack = _base_smoke_pack()
    pack["ocr_tests"][0]["expected_merged_lines"][0]["x2"] = 999.0
    (tmp_path / "smoke_test_pack.json").write_text(json.dumps(pack), encoding="utf-8")

    with pytest.raises(ValueError, match="spatial_line_clustering_merge"):
        SmokePackVerifier(tmp_path).verify_all()


def test_smoke_pack_verifier_fails_on_chronological_mismatch(tmp_path: Path) -> None:
    """Verify SmokePackVerifier raises ValueError when chronological track output differs."""
    pack = _base_smoke_pack()
    pack["ocr_tests"][1]["expected_lines"] = ["corrupted output"]
    (tmp_path / "smoke_test_pack.json").write_text(json.dumps(pack), encoding="utf-8")

    with pytest.raises(ValueError, match="chronological_track_accumulation"):
        SmokePackVerifier(tmp_path).verify_all()


def test_smoke_pack_verifier_fails_on_unhandled_ocr_scope(tmp_path: Path) -> None:
    """Verify SmokePackVerifier fails when an unknown OCR smoke scope is present."""
    pack = _base_smoke_pack()
    pack["ocr_tests"].append({"scope": "new_unhandled_ocr_smoke"})
    (tmp_path / "smoke_test_pack.json").write_text(json.dumps(pack), encoding="utf-8")

    with pytest.raises(ValueError, match="Unhandled OCR smoke test scope: new_unhandled_ocr_smoke"):
        SmokePackVerifier(tmp_path).verify_all()


def test_smoke_pack_verifier_fails_on_unhandled_section(tmp_path: Path) -> None:
    """Verify SmokePackVerifier fails when an unknown *_tests section is present."""
    pack = _base_smoke_pack()
    pack["new_modality_tests"] = [{"case": "x"}]
    (tmp_path / "smoke_test_pack.json").write_text(json.dumps(pack), encoding="utf-8")

    with pytest.raises(ValueError, match="Unhandled smoke test sections"):
        SmokePackVerifier(tmp_path).verify_all()
