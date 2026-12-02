"""Parity verifier for Android smoke_test_pack.json against bundle models and algorithms."""

from __future__ import annotations

import base64
import io
import json
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
from PIL import Image

from meme_organizer.extraction.asr.sherpa_onnx_asr_extractor import SherpaOnnxAsrExtractor
from meme_organizer.extraction.ocr.chronological_track_accumulator import (
    ChronologicalTrackAccumulator,
    TimestampedText,
)
from meme_organizer.extraction.ocr.fast_video_ocr_pipeline import FastVideoOcrPipeline
from meme_organizer.extraction.ocr.spatial_line_clusterer import SpatialLineClusterer

KNOWN_PACK_KEYS = frozenset(
    {
        "samples",
        "similarity_tests",
        "hybrid_ranking_tests",
        "fusion_tests",
        "ocr_tests",
        "asr_tests",
    }
)


@dataclass
class SmokeVerificationReport:
    """Summary of verified smoke test cases."""

    passed: list[str] = field(default_factory=list)


class SmokePackVerifier:
    """Verifies smoke_test_pack.json entries against local ONNX models and Python logic."""

    def __init__(self, bundle_dir: Path, require_all_models: bool = False) -> None:
        """Initialize verifier for a bundle directory."""
        self.bundle_dir = bundle_dir
        self.require_all_models = require_all_models

    def verify_all(self) -> SmokeVerificationReport:
        """Verify all smoke tests in smoke_test_pack.json and fail on any unhandled test."""
        smoke_path = self.bundle_dir / "smoke_test_pack.json"
        if not smoke_path.exists():
            msg = f"Missing smoke_test_pack.json in {self.bundle_dir}"
            raise FileNotFoundError(msg)

        pack: dict[str, Any] = json.loads(smoke_path.read_text(encoding="utf-8"))
        unknown_test_keys = [k for k in pack if k.endswith("_tests") and k not in KNOWN_PACK_KEYS]
        if unknown_test_keys:
            msg = f"Unhandled smoke test sections: {unknown_test_keys}"
            raise ValueError(msg)

        report = SmokeVerificationReport()
        self._verify_fusion_tests(pack, report)
        self._verify_ocr_tests(pack, report)
        self._verify_asr_tests(pack, report)
        return report

    def _verify_fusion_tests(self, pack: dict[str, Any], report: SmokeVerificationReport) -> None:
        """Verify gated_attention_fusion.onnx outputs against fusion_tests."""
        fusion_tests = pack.get("fusion_tests", [])
        if not fusion_tests:
            return

        fusion_path = self.bundle_dir / "gated_attention_fusion.onnx"
        if not fusion_path.exists():
            msg = f"Missing {fusion_path.name} for fusion_tests verification"
            raise FileNotFoundError(msg)

        sess = onnxruntime.InferenceSession(str(fusion_path), providers=["CPUExecutionProvider"])
        for idx, case in enumerate(fusion_tests):
            q_emb = np.array([case["query_emb"]], dtype=np.float32)
            c_scores = np.array(case["channel_scores"], dtype=np.float32)
            c_mask = np.array(case["channel_mask"], dtype=bool)
            expected = np.array(case["expected_fused_scores"], dtype=np.float32)
            atol = float(case.get("atol", 1e-4))

            actual = sess.run(None, {"query_emb": q_emb, "channel_scores": c_scores, "channel_mask": c_mask})[0]
            if not np.allclose(actual, expected, atol=atol):
                msg = f"fusion_tests[{idx}] mismatch: expected {expected.tolist()}, got {actual.tolist()}"
                raise ValueError(msg)
            report.passed.append(f"fusion_tests[{idx}]")

    def _verify_ocr_tests(self, pack: dict[str, Any], report: SmokeVerificationReport) -> None:
        """Verify all OCR smoke tests and fail on any unhandled scope."""
        for case in pack.get("ocr_tests", []):
            scope = case.get("scope", "unknown")
            if scope == "spatial_line_clustering_merge":
                self._verify_spatial_line_clustering(case)
            elif scope == "chronological_track_accumulation":
                self._verify_chronological_tracking(case)
            elif scope == "yolo_detector_and_rec_real_scene":
                self._verify_ocr_real_scene(case)
            else:
                msg = f"Unhandled OCR smoke test scope: {scope}"
                raise ValueError(msg)
            report.passed.append(scope)

    def _verify_ocr_real_scene(self, case: dict[str, Any]) -> None:
        """Verify YOLO11n-text + PP-OCRv5 ONNX inference on ocr_smoke_reference image."""
        det_path = self._resolve_first_existing(
            [
                self.bundle_dir / "yolo11n_text_int8.onnx",
                self.bundle_dir / "yolo11n_text.onnx",
                Path("models/ocr/detectors/yolo11n-text.int8.onnx"),
                Path("models/ocr/detectors/yolo11n-text.onnx"),
            ],
            "OCR detector ONNX model",
        )
        rec_path = self._resolve_first_existing(
            [
                self.bundle_dir / "ppocrv5_rec_int8.onnx",
                self.bundle_dir / "inference.onnx",
                Path("models/ocr/cyrillic_ppocrv5/inference.onnx"),
            ],
            "OCR recognizer ONNX model",
        )
        keys_path = self._resolve_first_existing(
            [
                self.bundle_dir / "ppocrv5_dict.txt",
                self.bundle_dir / "dict.txt",
                Path("models/ocr/cyrillic_ppocrv5/dict.txt"),
            ],
            "OCR dictionary file",
        )

        img_bytes = base64.b64decode(case["image_base64_png"])
        frame = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))[:, :, ::-1].copy()

        pipeline = FastVideoOcrPipeline(
            detector_type="yolo",
            det_model_path=str(det_path),
            rec_model_path=str(rec_path),
            rec_keys_path=str(keys_path),
        )
        boxes = pipeline._detect_boxes(frame)
        if not boxes:
            msg = "yolo_detector_and_rec_real_scene: detector returned 0 boxes"
            raise ValueError(msg)

        crops = [pipeline._extract_crop(frame, box) for box in boxes]
        rec_res, _ = pipeline.engine.text_rec(crops)
        recognized_text = " ".join(text.strip() for text, _conf in rec_res if text.strip()).lower()
        expected_text = str(case["expected_text"]).strip().lower()
        if expected_text not in recognized_text:
            msg = (
                f"yolo_detector_and_rec_real_scene text mismatch: "
                f"expected '{expected_text}' in '{recognized_text}'"
            )
            raise ValueError(msg)

        if "expected_bounding_box" in case:
            tol = float(case.get("tolerance_pixels", 8))
            exp_box = np.array(case["expected_bounding_box"], dtype=np.float32)
            matched = any(
                np.all(
                    np.abs(
                        np.array(
                            [
                                float(np.min(b[:, 0])),
                                float(np.min(b[:, 1])),
                                float(np.max(b[:, 0])),
                                float(np.max(b[:, 1])),
                            ],
                            dtype=np.float32,
                        )
                        - exp_box
                    )
                    <= tol
                )
                for b in boxes
            )
            if not matched:
                msg = f"yolo_detector_and_rec_real_scene: no box within {tol}px of {exp_box.tolist()}"
                raise ValueError(msg)

    def _verify_spatial_line_clustering(self, case: dict[str, Any]) -> None:
        """Verify SpatialLineClusterer output matches expected_merged_lines."""
        raw_boxes = [
            [float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])]
            for b in case["input_word_boxes"]
        ]
        merged = SpatialLineClusterer().cluster_and_merge(raw_boxes)
        expected = case["expected_merged_lines"]
        if len(merged) != len(expected):
            msg = f"spatial_line_clustering_merge count mismatch: expected {len(expected)}, got {len(merged)}"
            raise ValueError(msg)

        for idx, (actual_box, exp_box) in enumerate(zip(merged, expected, strict=True)):
            arr = np.asarray(actual_box, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[0] >= 4:
                actual_rect = np.array(
                    [
                        float(np.min(arr[:, 0])),
                        float(np.min(arr[:, 1])),
                        float(np.max(arr[:, 0])),
                        float(np.max(arr[:, 1])),
                    ],
                    dtype=np.float32,
                )
            else:
                actual_rect = arr
            exp_coords = np.array([exp_box["x1"], exp_box["y1"], exp_box["x2"], exp_box["y2"]], dtype=np.float32)
            if not np.allclose(actual_rect, exp_coords, atol=1e-3):
                msg = (
                    f"spatial_line_clustering_merge[{idx}] mismatch: "
                    f"expected {exp_coords.tolist()}, got {actual_rect.tolist()}"
                )
                raise ValueError(msg)

    def _verify_chronological_tracking(self, case: dict[str, Any]) -> None:
        """Verify ChronologicalTrackAccumulator output matches expected_lines."""
        events = [
            TimestampedText(
                text=ev["text"],
                t_start=float(ev["t_start"]),
                t_end=float(ev["t_end"]),
                confidence=float(ev["confidence"]),
            )
            for ev in case["input_events"]
        ]
        acc = ChronologicalTrackAccumulator(
            time_window_s=float(case.get("time_window_s", 1.5)),
            fuzzy_threshold=float(case.get("fuzzy_threshold", 0.82)),
        )
        actual = acc.assemble(events)
        expected = case["expected_lines"]
        if actual != expected:
            msg = f"chronological_track_accumulation mismatch: expected {expected}, got {actual}"
            raise ValueError(msg)

    def _verify_asr_tests(self, pack: dict[str, Any], report: SmokeVerificationReport) -> None:
        """Verify all ASR smoke tests against GigaAM-v3 ONNX and fail on unhandled cases."""
        asr_tests = pack.get("asr_tests", [])
        if not asr_tests:
            return

        model_path = self._resolve_first_existing(
            [
                self.bundle_dir / "gigaam_v3_e2e_ctc_int8.onnx",
                Path("models/asr/gigaam-v3-e2e-ctc/model.int8.onnx"),
            ],
            "ASR ONNX model",
        )
        tokens_path = self._resolve_first_existing(
            [
                self.bundle_dir / "gigaam_v3_e2e_ctc_tokens.txt",
                Path("models/asr/gigaam-v3-e2e-ctc/tokens.txt"),
            ],
            "ASR tokens file",
        )
        extractor = SherpaOnnxAsrExtractor(
            model_type="nemo_ctc",
            nemo_ctc_path=model_path,
            tokens_path=tokens_path,
        )

        for case in asr_tests:
            case_name = case.get("case", "unknown")
            if case_name not in {"silence", "speech_phrase"}:
                msg = f"Unhandled ASR smoke test case: {case_name}"
                raise ValueError(msg)

            wav_bytes = base64.b64decode(case["wav_base64"])
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            audio = pcm.astype(np.float32) / 32768.0
            result = extractor.transcribe(audio, sample_rate=sr)

            actual_text = result.text.strip().lower()
            expected_text = str(case["expected_text"]).strip().lower()
            if actual_text != expected_text:
                msg = f"asr:{case_name} text mismatch: expected '{expected_text}', got '{actual_text}'"
                raise ValueError(msg)
            report.passed.append(f"asr:{case_name}")

    @staticmethod
    def _resolve_first_existing(candidates: list[Path], label: str) -> Path:
        """Return the first existing path from candidates or raise FileNotFoundError."""
        for path in candidates:
            if path.exists():
                return path
        checked = ", ".join(str(p) for p in candidates)
        msg = f"Missing {label}; checked: {checked}"
        raise FileNotFoundError(msg)
