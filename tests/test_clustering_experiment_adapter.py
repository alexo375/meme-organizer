"""Tests for ClusteringExperimentAdapter."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np

from meme_organizer.data.embedding_store import EmbeddingStore
from meme_organizer.evaluation.clustering.clustering_experiment_adapter import ClusteringExperimentAdapter

if TYPE_CHECKING:
    from pathlib import Path


def test_clustering_adapter_finds_clusters_and_computes_metrics(tmp_path: Path) -> None:
    db_path = tmp_path / "embeddings.db"
    gold_path = tmp_path / "gold.jsonl"

    records = [{"file_hash": f"h{i}", "silver_filename": f"meme_{i}.jpg"} for i in range(7)]
    gold_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    store = EmbeddingStore(db_path=db_path)
    ocr_vecs = {
        "h0": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "h1": np.array([0.99, 0.05, 0.0], dtype=np.float32),
        "h2": np.array([0.98, 0.08, 0.0], dtype=np.float32),
        "h3": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "h4": np.array([0.05, 0.99, 0.0], dtype=np.float32),
        "h5": np.array([0.08, 0.98, 0.0], dtype=np.float32),
        "h6": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }
    store.put_batch(ocr_vecs, modality="ocr", model_id="yolo11n-ppocrv5-e5-small")

    adapter = ClusteringExperimentAdapter(
        algorithm="agglomerative",
        modality="ocr",
        distance_threshold=0.2,
        db_path=db_path,
        gold_path=gold_path,
    )
    adapter.prepare()
    adapter.execute()
    metrics = adapter.compute_quality_metrics()
    assert metrics["n_samples_active"] == 7.0
    assert metrics["n_clusters"] == 2.0
    assert metrics["silhouette_score"] > 0.8
    assert metrics["coverage"] > 0.8
