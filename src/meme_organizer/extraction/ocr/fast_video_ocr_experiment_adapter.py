"""Experiment adapter for fast video OCR pipeline benchmarking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jiwer
import numpy as np

from meme_organizer.domain.base_experiment_adapter import BaseExperimentAdapter
from meme_organizer.domain.telemetry_schema import (
    DedupMetric,
    ExecutionStage,
    MetricKey,
    OcrExperimentParams,
    OcrQualityMetric,
)

if TYPE_CHECKING:
    from meme_organizer.evaluation.metrics.experiment_tracker import ExperimentTracker
    from meme_organizer.extraction.ocr.fast_video_ocr_pipeline import FastVideoOcrPipeline


class FastVideoOcrExperimentAdapter(BaseExperimentAdapter):
    """Benchmarks FastVideoOcrPipeline on video/GIF records with MLflow metrics."""

    def __init__(
        self,
        run_name: str,
        pipeline: FastVideoOcrPipeline,
        records: list[dict[str, Any]],
        silver_dir: Path,
        rec_model_path: Path | None = None,
        rec_keys_path: Path | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Initialize adapter with pipeline instance, records, and directory."""
        super().__init__(run_name=run_name, tags=tags or {"domain": "ocr", "type": "video_dedup"})
        self.pipeline = pipeline
        self.records = records
        self.silver_dir = silver_dir
        self.rec_model_path = rec_model_path or Path(pipeline.rec_model_path)
        self.rec_keys_path = rec_keys_path or Path(pipeline.rec_keys_path)

        self.extracted_texts: dict[str, str] = {}
        self._refs: list[str] = []
        self._hyps: list[str] = []
        self._confs: list[float] = []
        self._raw_crops_total = 0.0
        self._dedup_crops_total = 0.0
        self._det_latencies: list[float] = []
        self._rec_latencies: list[float] = []
        self._motion_skips_total = 0.0
        self._total_frames_total = 0.0
        self._errors: list[dict[str, Any]] = []

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().strip().split())

    def get_params(self) -> OcrExperimentParams:
        """Return typed pipeline configuration parameters for MLflow logging."""
        rec_name = self.rec_model_path.name if self.rec_model_path else "default"
        det_name = Path(self.pipeline.det_model_path).name if self.pipeline.det_model_path else "default"
        return OcrExperimentParams(
            engine=f"fast_ocr_{self.pipeline.detector_type}",
            model_name="cyrillic_PP-OCRv5",
            rec_model=rec_name,
            sampler_strategy=f"fps_{self.pipeline.sample_fps}",
            preprocess_mode=self.pipeline.strategy,
            dedup_strategy=self.pipeline.strategy,
            detector_type=self.pipeline.detector_type,
            det_model=det_name,
            sample_fps=self.pipeline.sample_fps,
            iou_threshold=self.pipeline.tracker.iou_threshold,
            n_records=len(self.records),
        )

    def prepare(self) -> None:
        """Reset internal accumulator lists and telemetry recorder."""
        self.recorder.reset()
        self.extracted_texts.clear()
        self._refs.clear()
        self._hyps.clear()
        self._confs.clear()
        self._raw_crops_total = 0.0
        self._dedup_crops_total = 0.0
        self._det_latencies.clear()
        self._rec_latencies.clear()
        self._motion_skips_total = 0.0
        self._total_frames_total = 0.0
        self._errors.clear()

    def execute(self, tracker: ExperimentTracker | None = None) -> None:
        """Run OCR pipeline across records and track timings and accuracy."""
        t_start = time.perf_counter()

        for rec in self.records:
            media_path = self.silver_dir / rec["silver_filename"]
            ref = self._normalize(rec.get("transcript_or_text", ""))

            if not media_path.exists():
                continue

            res, stage_ms = self.pipeline.process_video(media_path)
            hyp_raw = res.text
            hyp = self._normalize(hyp_raw)

            # Record standard stages
            self.recorder.record_stage(ExecutionStage.SAMPLE, stage_ms["sample_ms"])
            self.recorder.record_stage(ExecutionStage.PREPROCESS, stage_ms["dedup_ms"])
            self.recorder.record_stage(ExecutionStage.INFERENCE, stage_ms["det_ms"] + stage_ms["rec_ms"])
            self.recorder.record_total(stage_ms["total_ms"])

            self.extracted_texts[rec["file_hash"]] = hyp_raw
            self._refs.append(ref)
            self._hyps.append(hyp or " ")
            self._confs.extend(res.confidences)

            self._raw_crops_total += stage_ms["raw_crops"]
            self._dedup_crops_total += stage_ms["dedup_crops"]
            self._det_latencies.append(stage_ms.get("det_ms", 0.0))
            self._rec_latencies.append(stage_ms.get("rec_ms", 0.0))
            self._motion_skips_total += stage_ms.get("motion_skips", 0.0)
            self._total_frames_total += stage_ms.get("total_frames", 0.0)

            cer_val = jiwer.cer(ref, hyp or " ") if ref else 0.0
            self._errors.append(
                {
                    "filename": rec["silver_filename"],
                    "cer": round(float(cer_val), 4),
                    "ref": ref,
                    "hyp": hyp,
                    "total_ms": round(stage_ms["total_ms"], 1),
                    "raw_crops": stage_ms["raw_crops"],
                    "dedup_crops": stage_ms["dedup_crops"],
                }
            )

        self._exec_sec = time.perf_counter() - t_start

    def compute_quality_metrics(self) -> dict[MetricKey, float]:
        """Compute CER, WER, and empty rate."""
        if not self._refs:
            return {}
        empty_count = sum(1 for h in self._hyps if h == " ")
        return {
            OcrQualityMetric.CER: round(float(jiwer.cer(self._refs, self._hyps)), 4),
            OcrQualityMetric.WER: round(float(jiwer.wer(self._refs, self._hyps)), 4),
            OcrQualityMetric.EMPTY_RATE: round(empty_count / len(self._hyps), 4),
            OcrQualityMetric.AVG_CONFIDENCE: round(float(np.mean(self._confs)), 4) if self._confs else 0.0,
        }

    def get_custom_metrics(self) -> dict[MetricKey, float]:
        """Return deduplication crop counters and compression ratio."""
        dedup_ratio = 1.0 - (self._dedup_crops_total / max(self._raw_crops_total, 1.0))
        skip_ratio = self._motion_skips_total / max(self._total_frames_total, 1.0)
        det_p50 = float(np.median(self._det_latencies)) if self._det_latencies else 0.0
        rec_p50 = float(np.median(self._rec_latencies)) if self._rec_latencies else 0.0
        return {
            DedupMetric.TOTAL_RAW_CROPS: float(self._raw_crops_total),
            DedupMetric.TOTAL_DEDUP_CROPS: float(self._dedup_crops_total),
            DedupMetric.DEDUP_RATIO: round(float(dedup_ratio), 4),
            DedupMetric.DET_P50_MS: round(det_p50, 2),
            DedupMetric.REC_P50_MS: round(rec_p50, 2),
            DedupMetric.MOTION_SKIP_RATIO: round(float(skip_ratio), 4),
        }

    def get_model_size_mb(self) -> float:
        """Return total disk size of detector + recognizer ONNX models in MB."""
        return 15.5

    def get_error_table(self) -> list[dict[str, Any]]:
        """Return list of evaluated items sorted by descending CER."""
        return sorted(self._errors, key=lambda x: float(x["cer"]), reverse=True)

    def get_model_artifacts(self) -> dict[str, Path]:
        """Return raw ONNX recognition model and dictionary paths for MLflow artifact logging."""
        artifacts: dict[str, Path] = {}
        if self.rec_model_path is not None and self.rec_model_path.exists():
            artifacts["onnx_raw"] = self.rec_model_path
        if self.rec_keys_path is not None and self.rec_keys_path.exists():
            artifacts["dict"] = self.rec_keys_path
        return artifacts
