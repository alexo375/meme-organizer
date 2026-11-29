"""Performance recorder collecting stage latencies and computing standardized percentiles."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from meme_organizer.domain.telemetry_schema import ExecutionStage, PerformanceMetricKey


class PerformanceRecorder:
    """Collects stage-wise latencies and computes standardized performance percentiles."""

    def __init__(self) -> None:
        """Initialize empty stage timing buckets."""
        self._timings: dict[ExecutionStage, list[float]] = defaultdict(list)
        self._total_timings: list[float] = []

    def reset(self) -> None:
        """Clear all accumulated stage latencies."""
        self._timings.clear()
        self._total_timings.clear()

    def record_stage(self, stage: ExecutionStage, latency_ms: float) -> None:
        """Record a single latency measurement in milliseconds for an execution stage."""
        self._timings[stage].append(max(0.0, float(latency_ms)))

    def record_total(self, total_ms: float) -> None:
        """Record end-to-end latency for an individual processed item."""
        self._total_timings.append(max(0.0, float(total_ms)))

    def compute_metrics(
        self,
        exec_sec: float,
        model_size_mb: float,
    ) -> dict[PerformanceMetricKey, float]:
        """Compute P50, P95, throughput, and size metrics from collected timings."""
        metrics: dict[PerformanceMetricKey, float] = {}

        if self._timings.get(ExecutionStage.SAMPLE):
            arr = np.array(self._timings[ExecutionStage.SAMPLE])
            metrics[PerformanceMetricKey.SAMPLE_P50_MS] = round(float(np.percentile(arr, 50)), 2)
            metrics[PerformanceMetricKey.SAMPLE_P95_MS] = round(float(np.percentile(arr, 95)), 2)
        else:
            metrics[PerformanceMetricKey.SAMPLE_P50_MS] = 0.0
            metrics[PerformanceMetricKey.SAMPLE_P95_MS] = 0.0

        if self._timings.get(ExecutionStage.PREPROCESS):
            arr = np.array(self._timings[ExecutionStage.PREPROCESS])
            metrics[PerformanceMetricKey.PREPROCESS_P50_MS] = round(float(np.percentile(arr, 50)), 2)
        else:
            metrics[PerformanceMetricKey.PREPROCESS_P50_MS] = 0.0

        if self._timings.get(ExecutionStage.INFERENCE):
            arr = np.array(self._timings[ExecutionStage.INFERENCE])
            metrics[PerformanceMetricKey.INFERENCE_P50_MS] = round(float(np.percentile(arr, 50)), 2)
            metrics[PerformanceMetricKey.INFERENCE_P95_MS] = round(float(np.percentile(arr, 95)), 2)
        else:
            metrics[PerformanceMetricKey.INFERENCE_P50_MS] = 0.0
            metrics[PerformanceMetricKey.INFERENCE_P95_MS] = 0.0

        if self._timings.get(ExecutionStage.POSTPROCESS):
            arr = np.array(self._timings[ExecutionStage.POSTPROCESS])
            metrics[PerformanceMetricKey.POSTPROCESS_P50_MS] = round(float(np.percentile(arr, 50)), 2)

        if not self._total_timings and ExecutionStage.INFERENCE in self._timings:
            # Fallback to sum of available stages if explicit total was not recorded
            n_items = len(self._timings[ExecutionStage.INFERENCE])
            sums = np.zeros(n_items)
            for stage_list in self._timings.values():
                if len(stage_list) == n_items:
                    sums += np.array(stage_list)
            self._total_timings = sums.tolist()

        if self._total_timings:
            arr_total = np.array(self._total_timings)
            metrics[PerformanceMetricKey.TOTAL_P50_MS] = round(float(np.percentile(arr_total, 50)), 2)
            metrics[PerformanceMetricKey.TOTAL_P95_MS] = round(float(np.percentile(arr_total, 95)), 2)
            items_count = len(self._total_timings)
            metrics[PerformanceMetricKey.THROUGHPUT] = round(items_count / max(exec_sec, 1e-6), 2)
        else:
            metrics[PerformanceMetricKey.TOTAL_P50_MS] = 0.0
            metrics[PerformanceMetricKey.TOTAL_P95_MS] = 0.0
            metrics[PerformanceMetricKey.THROUGHPUT] = 0.0

        metrics[PerformanceMetricKey.MODEL_SIZE_MB] = round(float(model_size_mb), 2)
        return metrics
