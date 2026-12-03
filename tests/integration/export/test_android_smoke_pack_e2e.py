"""Integration test verifying all Android OCR and ASR smoke tests against real ONNX models."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from meme_organizer.export.bundle.bundle_profiles import PROFILES
from meme_organizer.export.bundle.mobile_bundle_builder import MobileBundleBuilder
from meme_organizer.export.bundle.multimodal_bundle_packager import MultimodalBundlePackager
from meme_organizer.export.bundle.smoke_pack_verifier import SmokePackVerifier

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("profile_id", sorted(PROFILES.keys()))
def test_android_ocr_and_asr_smoke_pack_e2e(tmp_path: Path, profile_id: str) -> None:
    """Generate multimodal smoke_test_pack.json and verify all OCR and ASR cases with real ONNX."""
    profile = PROFILES[profile_id]
    builder = MobileBundleBuilder(profile=profile, work_dir=tmp_path, run_full_eval=False)
    builder.bundle_dir.mkdir(parents=True, exist_ok=True)
    (builder.bundle_dir / "smoke_test_pack.json").write_text(json.dumps({}), encoding="utf-8")

    MultimodalBundlePackager(builder.bundle_dir, builder.profile).append_smoke_tests()
    report = SmokePackVerifier(builder.bundle_dir).verify_all()

    assert "yolo_detector_and_rec_real_scene" in report.passed
    assert "spatial_line_clustering_merge" in report.passed
    assert "chronological_track_accumulation" in report.passed
    assert "asr:silence" in report.passed
    assert "asr:speech_phrase" in report.passed
