"""Базовый контракт для доменных адаптеров экспериментов."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from meme_organizer.domain.performance_recorder import PerformanceRecorder

if TYPE_CHECKING:
    from pathlib import Path

    from meme_organizer.domain.telemetry_schema import (
        BaseExperimentParams,
        MetricKey,
        PerformanceMetricKey,
    )
    from meme_organizer.evaluation.metrics.experiment_tracker import ExperimentTracker


class BaseExperimentAdapter(ABC):
    """Abstract adapter defining the lifecycle hooks for any ML experiment domain."""

    run_name: str = "experiment"
    tags: dict[str, str]

    def __init__(self, run_name: str, tags: dict[str, str] | None = None) -> None:
        """Initialize adapter with MLflow run name and optional tags."""
        self.run_name = run_name
        self.tags = tags or {}
        self.recorder = PerformanceRecorder()
        self._exec_sec: float = 0.0

    @abstractmethod
    def get_params(self) -> BaseExperimentParams:
        """Return structured hyperparameters and configuration schema to log."""
        raise NotImplementedError

    @abstractmethod
    def prepare(self) -> None:
        """Load weights, datasets, or build indices before execution."""
        raise NotImplementedError

    @abstractmethod
    def execute(self, tracker: ExperimentTracker | None = None) -> None:
        """Run training/inference and record timing and predictions."""
        raise NotImplementedError

    @abstractmethod
    def compute_quality_metrics(self) -> dict[MetricKey, float]:
        """Return domain-specific quality metrics (e.g., CER/WER or MRR/Recall)."""
        raise NotImplementedError

    @abstractmethod
    def get_model_size_mb(self) -> float:
        """Return model disk footprint in megabytes."""
        raise NotImplementedError

    @abstractmethod
    def get_model_artifacts(self) -> dict[str, Path]:
        """Return mapping of artifact label to file path. Must not be empty."""
        raise NotImplementedError

    def compute_performance_metrics(self) -> dict[PerformanceMetricKey, float]:
        """Compute standardized latency, throughput, and size metrics from recorded stages."""
        return self.recorder.compute_metrics(self._exec_sec, self.get_model_size_mb())

    def get_custom_metrics(self) -> dict[MetricKey, float]:
        """Optional domain-specific metric extensions (e.g. dedup ratio). Default empty."""
        return {}

    def get_error_table(self) -> list[dict[str, Any]]:
        """Return top-K worst error rows for CSV artifact logging."""
        return []
