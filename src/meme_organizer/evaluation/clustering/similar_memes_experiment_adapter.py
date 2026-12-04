"""Experiment adapter for evaluating kNN 'Similar Memes' over visual and audio channels."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import numpy as np

from meme_organizer.data.embedding_store import DEFAULT_EMBEDDINGS_DB
from meme_organizer.domain.base_experiment_adapter import BaseExperimentAdapter
from meme_organizer.evaluation.clustering.group_preview_renderer import (
    GroupPreviewRenderer,
    PreviewGroup,
    PreviewItem,
)
from meme_organizer.retrieval.similar_memes_finder import SimilarMemesFinder

DEFAULT_GOLD_PATH = Path("data/gold/gold_dataset.jsonl")


class SimilarMemesExperimentAdapter(BaseExperimentAdapter):
    """Evaluates SimilarMemesFinder across the gold dataset and logs MLflow artifacts."""

    def __init__(
        self,
        visual_threshold: float = 0.80,
        audio_threshold: float = 0.97,
        top_k: int = 5,
        db_path: Path = DEFAULT_EMBEDDINGS_DB,
        gold_path: Path = DEFAULT_GOLD_PATH,
    ) -> None:
        self._visual_threshold = visual_threshold
        self._audio_threshold = audio_threshold
        self._top_k = top_k
        self._db_path = db_path
        self._gold_path = gold_path
        self._hashes: list[str] = []
        self._names: dict[str, str] = {}
        self._results: dict[str, list[dict[str, Any]]] = {}

    def get_params(self) -> dict[str, Any]:  # type: ignore[override]
        """Return hyperparameters for MLflow logging."""
        return {
            "visual_threshold": self._visual_threshold,
            "audio_threshold": self._audio_threshold,
            "top_k": self._top_k,
        }

    def prepare(self) -> None:
        """Load dataset hashes and filenames."""
        records = [
            json.loads(line)
            for line in self._gold_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self._hashes = [str(r["file_hash"]) for r in records]
        self._names = {str(r["file_hash"]): str(r["silver_filename"]) for r in records}

    def execute(self, tracker: Any = None) -> None:
        """Run SimilarMemesFinder for all items and log JSON artifact to MLflow."""
        finder = SimilarMemesFinder(
            db_path=self._db_path,
            visual_threshold=self._visual_threshold,
            audio_threshold=self._audio_threshold,
        )
        self._results = {}
        for q_hash in self._hashes:
            matches = finder.find_similar(q_hash, self._hashes, top_k=self._top_k)
            if not matches:
                continue
            self._results[self._names[q_hash]] = [
                {
                    "silver_filename": self._names[m.file_hash],
                    "score": m.score,
                    "matched_by": m.matched_by,
                    "visual_sim": m.visual_sim,
                    "audio_sim": m.audio_sim,
                }
                for m in matches
            ]

        html_content = self._render_html()
        local_preview = Path("data/cache/similar_preview.html")
        local_preview.parent.mkdir(parents=True, exist_ok=True)
        local_preview.write_text(html_content, encoding="utf-8")

        if mlflow.active_run() is not None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                out_path = Path(tmp_dir) / "similar_memes.json"
                out_path.write_text(json.dumps(self._results, ensure_ascii=False, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(out_path))
                html_path = Path(tmp_dir) / "similar_preview.html"
                html_path.write_text(html_content, encoding="utf-8")
                mlflow.log_artifact(str(html_path))

    def compute_quality_metrics(self) -> dict[str, float]:  # type: ignore[override]
        """Compute coverage and match-count summary metrics."""
        n_total = len(self._hashes)
        n_with_matches = len(self._results)
        counts = [len(v) for v in self._results.values()]
        return {
            "n_total": float(n_total),
            "n_with_matches": float(n_with_matches),
            "coverage": round(n_with_matches / n_total, 4) if n_total > 0 else 0.0,
            "mean_matches": round(float(np.mean(counts)), 2) if counts else 0.0,
        }

    def get_model_size_mb(self) -> float:
        """KNN lookup has no serialized model weights."""
        return 0.0

    def get_model_artifacts(self) -> dict[str, Path]:
        """Return empty artifact mapping."""
        return {}

    def _render_html(self) -> str:
        groups = [
            PreviewGroup(
                title=q_name,
                items=[
                    PreviewItem(filename=q_name, meta="QUERY"),
                    *[
                        PreviewItem(
                            filename=str(m["silver_filename"]),
                            meta=f"score: {m['score']} ({m['matched_by']})",
                        )
                        for m in matches
                    ],
                ],
            )
            for q_name, matches in list(self._results.items())[:50]
        ]
        return GroupPreviewRenderer().render("Similar Memes (kNN)", groups)
