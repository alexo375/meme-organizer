"""Реестр доменных экспериментов и фабрик адаптеров для CLI-запуска."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from meme_organizer.config import AppConfig, MlflowConfig
from meme_organizer.domain.base_experiment_adapter import BaseExperimentAdapter

AdapterFactory = Callable[[AppConfig, dict[str, Any]], BaseExperimentAdapter]


@dataclass(frozen=True)
class ExperimentSpec:
    """Спецификация зарегистрированного доменного эксперимента."""

    name: str
    mlflow_experiment: str
    description: str
    factory: AdapterFactory


class ExperimentRegistry:
    """Реестр экспериментов для унифицированного запуска через CLI."""

    def __init__(self) -> None:
        self._specs: dict[str, ExperimentSpec] = {}

    def register(self, spec: ExperimentSpec) -> None:
        """Регистрирует спецификацию эксперимента по имени домена."""
        self._specs[spec.name] = spec

    def get(self, name: str) -> ExperimentSpec:
        """Возвращает спецификацию эксперимента или выбрасывает KeyError."""
        if name not in self._specs:
            available = ", ".join(sorted(self._specs))
            msg = f"Unknown experiment domain '{name}'. Available: {available}"
            raise KeyError(msg)
        return self._specs[name]

    def list_experiments(self) -> list[ExperimentSpec]:
        """Возвращает отсортированный список зарегистрированных экспериментов."""
        return [self._specs[k] for k in sorted(self._specs)]

    @staticmethod
    def parse_param_value(raw: str) -> bool | int | float | str:
        """Преобразует строковое значение CLI-параметра в bool, int, float или str."""
        lowered = raw.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        try:
            return int(raw)
        except ValueError:
            pass
        try:
            return float(raw)
        except ValueError:
            return raw

    @classmethod
    def parse_params(cls, raw_params: list[str]) -> dict[str, Any]:
        """Разбирает список параметров формата key=value в типизированный словарь."""
        parsed: dict[str, Any] = {}
        for item in raw_params:
            if "=" not in item:
                msg = f"Invalid parameter '{item}': expected key=value"
                raise ValueError(msg)
            key, value = item.split("=", 1)
            parsed[key.strip()] = cls.parse_param_value(value.strip())
        return parsed

    @staticmethod
    def _build_text_adapter(_config: AppConfig, params: dict[str, Any]) -> BaseExperimentAdapter:
        from meme_organizer.retrieval.text.text_experiment_adapter import TextExperimentAdapter

        return TextExperimentAdapter(**params)

    @staticmethod
    def _build_ocr_adapter(_config: AppConfig, params: dict[str, Any]) -> BaseExperimentAdapter:
        from meme_organizer.extraction.ocr.fast_video_ocr_experiment_adapter import FastVideoOcrExperimentAdapter

        return FastVideoOcrExperimentAdapter(**params)

    @staticmethod
    def _build_asr_adapter(_config: AppConfig, params: dict[str, Any]) -> BaseExperimentAdapter:
        from meme_organizer.extraction.asr.asr_experiment_adapter import AsrExperimentAdapter

        return AsrExperimentAdapter(**params)

    @staticmethod
    def _build_fusion_adapter(_config: AppConfig, params: dict[str, Any]) -> BaseExperimentAdapter:
        from meme_organizer.retrieval.fusion.fusion_experiment_adapter import FusionExperimentAdapter

        return FusionExperimentAdapter(**params)

    @staticmethod
    def _build_clustering_adapter(_config: AppConfig, params: dict[str, Any]) -> BaseExperimentAdapter:
        from meme_organizer.evaluation.clustering.clustering_experiment_adapter import ClusteringExperimentAdapter

        return ClusteringExperimentAdapter(**params)

    @staticmethod
    def _build_similar_adapter(_config: AppConfig, params: dict[str, Any]) -> BaseExperimentAdapter:
        from meme_organizer.evaluation.clustering.similar_memes_experiment_adapter import (
            SimilarMemesExperimentAdapter,
        )

        return SimilarMemesExperimentAdapter(**params)

    @classmethod
    def create_default(cls) -> ExperimentRegistry:
        """Создает реестр со стандартными доменами: text, ocr, asr, fusion."""
        registry = cls()
        registry.register(
            ExperimentSpec(
                name="text",
                mlflow_experiment=MlflowConfig.experiment_text,
                description="Text retrieval (BM25 + Multilingual-E5-Small LoRA)",
                factory=cls._build_text_adapter,
            )
        )
        registry.register(
            ExperimentSpec(
                name="ocr",
                mlflow_experiment=MlflowConfig.experiment_ocr,
                description="Fast video & image OCR (YOLO11n-Text + SpatialLineClusterer + PP-OCRv5)",
                factory=cls._build_ocr_adapter,
            )
        )
        registry.register(
            ExperimentSpec(
                name="asr",
                mlflow_experiment=MlflowConfig.experiment_asr,
                description="Audio speech recognition (GigaAM-v3 E2E CTC INT8)",
                factory=cls._build_asr_adapter,
            )
        )
        registry.register(
            ExperimentSpec(
                name="fusion",
                mlflow_experiment=MlflowConfig.experiment_fusion,
                description="4-channel late fusion (BM25 + Meta + OCR + ASR via GatedAttentionFusion)",
                factory=cls._build_fusion_adapter,
            )
        )
        registry.register(
            ExperimentSpec(
                name="clustering",
                mlflow_experiment="meme-organizer-clustering",
                description="Density and threshold clustering over cached OCR+ASR embeddings",
                factory=cls._build_clustering_adapter,
            )
        )
        registry.register(
            ExperimentSpec(
                name="similar",
                mlflow_experiment="meme-organizer-similar",
                description="kNN Similar Memes over visual (DINOv2) + audio (AST) channels",
                factory=cls._build_similar_adapter,
            )
        )
        return registry
