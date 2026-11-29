"""Unit tests for PerformanceRecorder and strict BaseExperimentAdapter contracts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from meme_organizer.domain.base_experiment_adapter import BaseExperimentAdapter
from meme_organizer.domain.performance_recorder import PerformanceRecorder
from meme_organizer.domain.telemetry_schema import (
    BaseExperimentParams,
    ExecutionStage,
    MetricKey,
    OcrExperimentParams,
    PerformanceMetricKey,
)
from meme_organizer.evaluation.pipeline.base_experiment_pipeline import BaseExperimentPipeline

if TYPE_CHECKING:
    from pathlib import Path


def test_performance_recorder_computes_exact_percentiles() -> None:
    rec = PerformanceRecorder()
    rec.record_stage(ExecutionStage.SAMPLE, 10.0)
    rec.record_stage(ExecutionStage.SAMPLE, 20.0)
    rec.record_stage(ExecutionStage.INFERENCE, 100.0)
    rec.record_stage(ExecutionStage.INFERENCE, 200.0)
    rec.record_total(110.0)
    rec.record_total(220.0)

    metrics = rec.compute_metrics(exec_sec=1.0, model_size_mb=15.5)

    assert metrics[PerformanceMetricKey.SAMPLE_P50_MS] == 15.0
    assert metrics[PerformanceMetricKey.INFERENCE_P50_MS] == 150.0
    assert metrics[PerformanceMetricKey.TOTAL_P50_MS] == 165.0
    assert metrics[PerformanceMetricKey.MODEL_SIZE_MB] == 15.5
    assert metrics[PerformanceMetricKey.THROUGHPUT] == 2.0


def test_base_adapter_cannot_be_instantiated_without_abstract_methods() -> None:
    class IncompleteAdapter(BaseExperimentAdapter):
        pass

    with pytest.raises(TypeError, match="Can't instantiate abstract class IncompleteAdapter"):
        IncompleteAdapter("incomplete")  # type: ignore[abstract]


def test_base_pipeline_fails_fast_on_empty_model_artifacts() -> None:
    class DummyAdapter(BaseExperimentAdapter):
        def get_params(self) -> BaseExperimentParams:
            return OcrExperimentParams(
                engine="dummy",
                model_name="dummy",
                rec_model="dummy",
                sampler_strategy="uniform",
                preprocess_mode="raw",
                n_records=1,
            )

        def prepare(self) -> None:
            pass

        def execute(self, tracker: Any = None) -> None:
            pass

        def compute_quality_metrics(self) -> dict[MetricKey, float]:
            return {}

        def get_model_size_mb(self) -> float:
            return 1.0

        def get_model_artifacts(self) -> dict[str, Path]:
            return {}  # Deliberately empty to trigger strict validation failure

    adapter = DummyAdapter("test_fail_fast")
    pipeline = BaseExperimentPipeline(tracker=None, adapter=adapter)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="returned empty get_model_artifacts()"):
        pipeline.run()
