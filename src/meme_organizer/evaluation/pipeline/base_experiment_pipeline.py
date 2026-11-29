"""Унифицированный шаблонный пайплайн для запуска и логирования доменных экспериментов."""

from __future__ import annotations

import csv
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlflow

from meme_organizer.config import MlflowConfig
from meme_organizer.domain.telemetry_schema import PerformanceMetricKey

if TYPE_CHECKING:
    from meme_organizer.domain.base_experiment_adapter import BaseExperimentAdapter
    from meme_organizer.evaluation.metrics.experiment_tracker import ExperimentTracker


class BaseExperimentPipeline:
    """Оркестрирует цикл prepare -> execute -> metrics -> artifacts для любого адаптера."""

    def __init__(self, tracker: ExperimentTracker, adapter: BaseExperimentAdapter) -> None:
        """Привязывает ExperimentTracker и доменный BaseExperimentAdapter."""
        self.tracker = tracker
        self.adapter = adapter

    def _validate_artifacts(self) -> dict[str, Path]:
        artifacts = self.adapter.get_model_artifacts()
        if not artifacts:
            raise RuntimeError(
                f"Adapter '{self.adapter.run_name}' returned empty get_model_artifacts(). "
                "Every experiment run must specify non-empty model artifacts."
            )
        for label, path in artifacts.items():
            if not path.exists():
                raise FileNotFoundError(
                    f"Model artifact '{label}' declared by '{self.adapter.run_name}' does not exist on disk: {path}"
                )
        return artifacts

    def run(self) -> dict[str, Any]:
        """Выполняет полный жизненный цикл эксперимента и логирует все группы метрик в MLflow."""
        artifacts = self._validate_artifacts()
        t0 = time.perf_counter()

        with self.tracker.start_run(run_name=self.adapter.run_name, tags=self.adapter.tags) as run_id:
            params_schema = self.adapter.get_params()
            mlflow.log_params(params_schema.to_mlflow_dict())

            self.adapter.prepare()
            self.adapter.execute(tracker=self.tracker)

            quality = self.adapter.compute_quality_metrics()
            performance = self.adapter.compute_performance_metrics()
            custom = self.adapter.get_custom_metrics()

            pipeline_time_sec = round(time.perf_counter() - t0, 3)
            performance[PerformanceMetricKey.PIPELINE_TIME_SEC] = pipeline_time_sec

            all_metrics: dict[str, float] = {}
            for k, v in quality.items():
                all_metrics[str(k)] = float(v)
            for k, v in performance.items():
                all_metrics[str(k)] = float(v)
            for k, v in custom.items():
                all_metrics[str(k)] = float(v)

            if all_metrics:
                mlflow.log_metrics(all_metrics)

            self._log_error_table(self.adapter.get_error_table()[: MlflowConfig.top_k_worst_errors])
            self._log_model_artifacts(artifacts)

        return {
            "run_id": run_id,
            "quality": {str(k): v for k, v in quality.items()},
            "performance": {str(k): v for k, v in performance.items()},
            "custom": {str(k): v for k, v in custom.items()},
        }

    @staticmethod
    def _log_error_table(rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "top15_errors.csv"
            fieldnames = list(rows[0].keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            mlflow.log_artifact(str(csv_path), artifact_path="errors")

    @staticmethod
    def _log_model_artifacts(artifacts: dict[str, Path]) -> None:
        for path in artifacts.values():
            if path.is_dir():
                mlflow.log_artifacts(str(path), artifact_path="model")
            else:
                mlflow.log_artifact(str(path), artifact_path="model")
