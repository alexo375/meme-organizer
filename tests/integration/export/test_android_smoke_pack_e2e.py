"""Integration test verifying all Android OCR and ASR smoke tests against real ONNX models."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from meme_organizer.export.bundle.bundle_profiles import PROFILES
from meme_organizer.export.bundle.mobile_bundle_builder import MobileBundleBuilder
from meme_organizer.export.bundle.smoke_pack_verifier import SmokePackVerifier

if TYPE_CHECKING:
    from pathlib import Path


def test_android_ocr_and_asr_smoke_pack_e2e(tmp_path: Path) -> None:
    """Generate multimodal smoke_test_pack.json and verify all OCR and ASR cases with real ONNX."""
    profile = PROFILES["mobile-v3.1.0"]
    builder = MobileBundleBuilder(profile=profile, work_dir=tmp_path, run_full_eval=False)
    builder.bundle_dir.mkdir(parents=True, exist_ok=True)
    (builder.bundle_dir / "smoke_test_pack.json").write_text(json.dumps({}), encoding="utf-8")

    builder._append_multimodal_smoke_tests()
    report = SmokePackVerifier(builder.bundle_dir).verify_all()

    assert "yolo_detector_and_rec_real_scene" in report.passed
    assert "spatial_line_clustering_merge" in report.passed
    assert "chronological_track_accumulation" in report.passed
    assert "asr:silence" in report.passed
    assert "asr:speech_phrase" in report.passed
