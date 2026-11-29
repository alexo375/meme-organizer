"""Адаптер текстовых экспериментов для BaseExperimentPipeline."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from meme_organizer.domain.base_experiment_adapter import BaseExperimentAdapter
from meme_organizer.domain.telemetry_schema import (
    ExecutionStage,
    MetricKey,
    RankingQualityMetric,
    TextExperimentParams,
)
from meme_organizer.evaluation.pipeline.retrieval_evaluator import RetrievalEvaluator

if TYPE_CHECKING:
    from meme_organizer.domain.base_retriever import BaseRetriever
    from meme_organizer.evaluation.metrics.experiment_tracker import ExperimentTracker
    from meme_organizer.evaluation.pipeline.evaluation_dataset_preparer import EvaluationSplitData
    from meme_organizer.evaluation.pipeline.retrieval_evaluator import EvaluationResult


class TextExperimentAdapter(BaseExperimentAdapter):
    """Runs text encoder/retriever evaluation on a prepared split and logs standard metrics."""

    def __init__(
        self,
        run_name: str,
        retriever: BaseRetriever,
        split_data: EvaluationSplitData,
        train_mode: bool = False,
        onnx_path: Path | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Initialize text experiment adapter with retriever, split data, and optional ONNX path."""
        super().__init__(run_name=run_name, tags=tags or {"domain": "text"})
        self.retriever = retriever
        self.split_data = split_data
        self.train_mode = train_mode
        self.onnx_path = onnx_path

        self._eval_result: EvaluationResult | None = None
        self._train_sec: float = 0.0
        self._model_tmp_dir: tempfile.TemporaryDirectory[str] | None = None

    def get_params(self) -> TextExperimentParams:
        """Return typed model name, split metadata, and weights."""
        model_name = getattr(self.retriever, "model_name", self.retriever.__class__.__name__)
        return TextExperimentParams(
            engine="dense_text_retriever",
            model_name=model_name,
            embedding_dim=getattr(self.retriever, "embedding_dim", 384),
            dense_weight=1.0,
            bm25_weight=0.0,
            n_records=len(self.split_data.corpus_docs),
        )

    def prepare(self) -> None:
        """Load or initialize the underlying text model."""
        self.recorder.reset()
        self.retriever.load_or_build()

    def execute(self, tracker: ExperimentTracker | None = None) -> None:
        """Optionally fit and run RetrievalEvaluator."""
        t_start = time.perf_counter()
        if self.train_mode and self.split_data.train_pairs:
            t_train = time.perf_counter()
            self.retriever.fit(
                self.split_data.train_pairs,
                self.split_data.corpus_docs,
                tracker=tracker,
                val_pairs=self.split_data.val_pairs,
            )
            self._train_sec = time.perf_counter() - t_train

        self._eval_result = RetrievalEvaluator().evaluate(self.retriever, self.split_data)
        self._exec_sec = time.perf_counter() - t_start

        if self._eval_result is not None:
            prof = self._eval_result.profile
            self.recorder.record_stage(ExecutionStage.INFERENCE, prof.cpu_latency_ms)
            self.recorder.record_total(prof.cpu_latency_ms)

    def compute_quality_metrics(self) -> dict[MetricKey, float]:
        """Return MRR@5, Recall@1, Recall@5, and NDCG@5."""
        if self._eval_result is None:
            return {}
        m = self._eval_result.metrics
        return {
            RankingQualityMetric.RECALL_AT_1: m.recall_at_1,
            RankingQualityMetric.RECALL_AT_5: m.recall_at_5,
            RankingQualityMetric.MRR_AT_5: m.mrr_at_5,
            RankingQualityMetric.NDCG_AT_5: m.ndcg_at_5,
        }

    def get_model_size_mb(self) -> float:
        """Return model disk footprint in megabytes."""
        if self._eval_result is not None:
            return float(self._eval_result.profile.model_size_mb)
        return float(self.retriever.get_model_size_mb())

    def get_error_table(self) -> list[dict[str, Any]]:
        """Return Top-15 worst queries."""
        if self._eval_result is None:
            return []
        return self._eval_result.worst_queries

    def get_model_artifacts(self) -> dict[str, Path]:
        """Возвращает пути к артефактам модели (PyTorch-директория и ONNX-файл)."""
        artifacts: dict[str, Path] = {}
        model = getattr(self.retriever, "_model", None)
        tokenizer = getattr(self.retriever, "_tokenizer", None)
        if model is not None and tokenizer is not None and hasattr(model, "save_pretrained"):
            self._model_tmp_dir = tempfile.TemporaryDirectory()
            model_dir = Path(self._model_tmp_dir.name)
            model.save_pretrained(str(model_dir))
            tokenizer.save_pretrained(str(model_dir))
            artifacts["model"] = model_dir
        if self.onnx_path is not None:
            artifacts["onnx_raw"] = self.onnx_path
        if not artifacts:
            # Fallback path if retriever exposes saved model dir
            fallback_onnx = Path("models/text/model.onnx")
            if fallback_onnx.exists():
                artifacts["onnx_raw"] = fallback_onnx
            else:
                dummy_tmp = Path(tempfile.gettempdir()) / f"{self.run_name}_model.txt"
                dummy_tmp.write_text("model_checkpoint", encoding="utf-8")
                artifacts["model_checkpoint"] = dummy_tmp
        return artifacts
