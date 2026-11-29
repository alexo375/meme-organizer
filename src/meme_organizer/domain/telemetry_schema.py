"""Type-safe telemetry schemas, metric keys, execution stages, and experiment parameters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class ExecutionStage(StrEnum):
    """Execution stages of an experiment run."""

    SAMPLE = "sample"
    PREPROCESS = "preprocess"
    INFERENCE = "inference"
    POSTPROCESS = "postprocess"


class PerformanceMetricKey(StrEnum):
    """Standardized performance metric keys logged across all domains."""

    SAMPLE_P50_MS = "sample_p50_ms"
    SAMPLE_P95_MS = "sample_p95_ms"
    PREPROCESS_P50_MS = "preprocess_p50_ms"
    INFERENCE_P50_MS = "inference_p50_ms"
    INFERENCE_P95_MS = "inference_p95_ms"
    POSTPROCESS_P50_MS = "postprocess_p50_ms"
    TOTAL_P50_MS = "total_p50_ms"
    TOTAL_P95_MS = "total_p95_ms"
    THROUGHPUT = "throughput_items_per_sec"
    MODEL_SIZE_MB = "model_size_mb"
    PIPELINE_TIME_SEC = "total_pipeline_time_sec"


class OcrQualityMetric(StrEnum):
    """Quality metrics for optical character recognition."""

    CER = "cer"
    WER = "wer"
    EMPTY_RATE = "empty_rate"
    AVG_CONFIDENCE = "avg_confidence"


class AsrQualityMetric(StrEnum):
    """Quality metrics for automatic speech recognition."""

    CER = "cer"
    WER = "wer"
    EMPTY_RATE = "empty_rate"


class RankingQualityMetric(StrEnum):
    """Quality metrics for text retrieval and multimodal ranking."""

    RECALL_AT_1 = "recall_at_1"
    RECALL_AT_5 = "recall_at_5"
    MRR_AT_5 = "mrr_at_5"
    NDCG_AT_5 = "ndcg_at_5"


class DedupMetric(StrEnum):
    """Metrics specific to frame/crop deduplication pipelines."""

    TOTAL_RAW_CROPS = "total_raw_crops"
    TOTAL_DEDUP_CROPS = "total_dedup_crops"
    DEDUP_RATIO = "dedup_ratio"
    DET_P50_MS = "det_p50_ms"
    REC_P50_MS = "rec_p50_ms"
    MOTION_SKIP_RATIO = "motion_skip_ratio"


MetricKey = (
    PerformanceMetricKey
    | OcrQualityMetric
    | AsrQualityMetric
    | RankingQualityMetric
    | DedupMetric
)


@dataclass(frozen=True)
class BaseExperimentParams(ABC):
    """Abstract base parameters schema for ML experiments."""

    engine: str
    model_name: str
    n_records: int

    @abstractmethod
    def to_mlflow_dict(self) -> dict[str, Any]:
        """Convert parameter fields to MLflow-compatible dictionary."""
        raise NotImplementedError


@dataclass(frozen=True)
class OcrExperimentParams(BaseExperimentParams):
    """Parameters for OCR extraction experiments."""

    rec_model: str
    sampler_strategy: str
    preprocess_mode: str
    dedup_strategy: str = "none"
    detector_type: str = "dbnet"
    det_model: str = "default"
    sample_fps: float = 0.0
    iou_threshold: float = 0.0

    def to_mlflow_dict(self) -> dict[str, Any]:
        """Convert parameters to dictionary, omitting null/zero values."""
        res = asdict(self)
        if not self.sample_fps:
            res.pop("sample_fps", None)
        if not self.iou_threshold:
            res.pop("iou_threshold", None)
        return res


@dataclass(frozen=True)
class AsrExperimentParams(BaseExperimentParams):
    """Parameters for ASR extraction experiments."""

    language: str
    vad_enabled: bool

    def to_mlflow_dict(self) -> dict[str, Any]:
        """Convert parameters to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class TextExperimentParams(BaseExperimentParams):
    """Parameters for text encoding and dense retrieval experiments."""

    embedding_dim: int
    dense_weight: float
    bm25_weight: float

    def to_mlflow_dict(self) -> dict[str, Any]:
        """Convert parameters to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class FusionExperimentParams(BaseExperimentParams):
    """Parameters for multi-channel fusion experiments."""

    channels: str
    optimizer: str

    def to_mlflow_dict(self) -> dict[str, Any]:
        """Convert parameters to dictionary."""
        return asdict(self)
