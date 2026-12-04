"""Clustering experiment adapter over cached OCR and ASR embeddings."""

from __future__ import annotations

import html
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score

from meme_organizer.data.embedding_store import DEFAULT_EMBEDDINGS_DB, EmbeddingStore
from meme_organizer.domain.base_experiment_adapter import BaseExperimentAdapter

DEFAULT_GOLD_PATH = Path("data/gold/gold_dataset.jsonl")


class ClusteringExperimentAdapter(BaseExperimentAdapter):
    """Evaluates density and threshold clustering over cached OCR+ASR embeddings."""

    def __init__(
        self,
        algorithm: str = "cosine_graph",
        modality: str = "ocr+asr",
        min_cluster_size: int = 2,
        eps: float = 0.15,
        distance_threshold: float = 0.15,
        sim_threshold: float = 0.85,
        db_path: Path = DEFAULT_EMBEDDINGS_DB,
        gold_path: Path = DEFAULT_GOLD_PATH,
    ) -> None:
        self._algorithm = algorithm
        self._modality = modality
        self._min_cluster_size = min_cluster_size
        self._eps = eps
        self._distance_threshold = distance_threshold
        self._sim_threshold = sim_threshold
        self._db_path = db_path
        self._gold_path = gold_path
        self._names: list[str] = []
        self._matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._labels: np.ndarray = np.empty((0,), dtype=np.int64)

    def get_params(self) -> dict[str, Any]:  # type: ignore[override]
        """Return hyperparameters for MLflow logging."""
        return {
            "algorithm": self._algorithm,
            "modality": self._modality,
            "min_cluster_size": self._min_cluster_size,
            "eps": self._eps,
            "distance_threshold": self._distance_threshold,
            "sim_threshold": self._sim_threshold,
        }

    def prepare(self) -> None:
        """Load active OCR/ASR embeddings from EmbeddingStore."""
        _, self._names, self._matrix = self._load_active_matrix()

    def execute(self, tracker: Any = None) -> None:
        """Run clustering, log cluster artifacts, and print summary."""
        if len(self._names) < 3:
            return
        self._labels = self._fit_predict(self._matrix)
        clusters = self._group_clusters(self._names, self._matrix, self._labels)
        self._log_clusters_artifact(clusters)
        self._print_clusters(clusters)

    def compute_quality_metrics(self) -> dict[str, float]:  # type: ignore[override]
        """Compute clustering geometry and coverage metrics."""
        if len(self._names) < 3 or len(self._labels) == 0:
            return {"n_samples_active": float(len(self._names)), "n_clusters": 0.0, "coverage": 0.0}
        return self._compute_metrics(self._matrix, self._labels)

    def get_model_size_mb(self) -> float:
        """Clustering algorithms have no serialized model weights."""
        return 0.0

    def get_model_artifacts(self) -> dict[str, Path]:
        """Return empty artifact mapping."""
        return {}

    def _load_active_matrix(self) -> tuple[list[str], list[str], np.ndarray]:
        records = [
            json.loads(line)
            for line in self._gold_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        all_hashes = [str(r["file_hash"]) for r in records]
        name_by_hash = {str(r["file_hash"]): str(r["silver_filename"]) for r in records}

        store = EmbeddingStore(db_path=self._db_path)
        parts: list[np.ndarray] = []
        common_hashes = list(all_hashes)

        if "ocr" in self._modality:
            found_ocr, mat_ocr = store.get_matrix(common_hashes, "ocr", "yolo11n-ppocrv5-e5-small")
            common_hashes = found_ocr
            parts.append(mat_ocr)
        if "asr" in self._modality:
            found_asr, mat_asr = store.get_matrix(common_hashes, "asr", "gigaam-v3-e5-small")
            if len(found_asr) != len(common_hashes):
                idx = {h: i for i, h in enumerate(common_hashes)}
                parts = [p[[idx[h] for h in found_asr]] for p in parts]
                common_hashes = found_asr
            parts.append(mat_asr)
        if "visual" in self._modality:
            found_vis, mat_vis = store.get_matrix(common_hashes, "visual", "dinov2-small")
            if len(found_vis) != len(common_hashes):
                idx = {h: i for i, h in enumerate(common_hashes)}
                parts = [p[[idx[h] for h in found_vis]] for p in parts]
                common_hashes = found_vis
            parts.append(mat_vis)
        if "audio" in self._modality:
            found_aud, mat_aud = store.get_matrix(common_hashes, "audio", "ast-audioset")
            if len(found_aud) != len(common_hashes):
                idx = {h: i for i, h in enumerate(common_hashes)}
                parts = [p[[idx[h] for h in found_aud]] for p in parts]
                common_hashes = found_aud
            parts.append(mat_aud)

        if not parts or not common_hashes:
            return [], [], np.empty((0, 0), dtype=np.float32)

        combined = np.hstack(parts) if len(parts) > 1 else parts[0]
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        combined = np.divide(combined, norms, out=np.zeros_like(combined), where=norms > 0)

        # Filter out near-identical empty-string vectors so silent memes do not form a false cluster.
        active_mask = np.ones(len(common_hashes), dtype=bool)
        if len(common_hashes) > 10:
            rounded = np.round(combined, 3)
            _, inverse, counts = np.unique(rounded, axis=0, return_inverse=True, return_counts=True)
            repeated_modes = np.where(counts > max(10, int(0.1 * len(common_hashes))))[0]
            if len(repeated_modes) > 0:
                active_mask = ~np.isin(inverse, repeated_modes)

        active_hashes = [h for h, keep in zip(common_hashes, active_mask, strict=True) if keep]
        active_names = [name_by_hash[h] for h in active_hashes]
        return active_hashes, active_names, combined[active_mask]

    def _fit_predict(self, matrix: np.ndarray) -> np.ndarray:
        if self._algorithm == "cosine_graph":
            sim = matrix @ matrix.T
            adj = (sim >= self._sim_threshold).astype(np.int8)
            np.fill_diagonal(adj, 0)
            _, comp_labels = connected_components(adj, directed=False)
            counts = np.bincount(comp_labels)
            return np.asarray(
                [int(c) if counts[c] >= self._min_cluster_size else -1 for c in comp_labels],
                dtype=np.int64,
            )
        if self._algorithm == "hdbscan":
            return np.asarray(HDBSCAN(min_cluster_size=self._min_cluster_size, metric="cosine").fit_predict(matrix), dtype=np.int64)
        if self._algorithm == "dbscan":
            return np.asarray(
                DBSCAN(eps=self._eps, min_samples=self._min_cluster_size, metric="cosine").fit_predict(matrix),
                dtype=np.int64,
            )
        if self._algorithm == "agglomerative":
            return np.asarray(
                AgglomerativeClustering(
                    n_clusters=None,
                    distance_threshold=self._distance_threshold,
                    metric="cosine",
                    linkage="average",
                ).fit_predict(matrix),
                dtype=np.int64,
            )
        msg = f"Unsupported clustering algorithm: {self._algorithm}"
        raise ValueError(msg)

    def _compute_metrics(self, matrix: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        n_total = len(labels)
        non_noise = labels != -1
        unique_clusters = [c for c in np.unique(labels) if c != -1]
        sizes = [int(np.sum(labels == c)) for c in unique_clusters]

        # For agglomerative, singleton clusters (size 1) are effectively ungrouped noise.
        if self._algorithm == "agglomerative":
            multi_clusters = [c for c, s in zip(unique_clusters, sizes, strict=True) if s >= 2]
            non_noise = np.isin(labels, multi_clusters)
            unique_clusters = multi_clusters
            sizes = [s for s in sizes if s >= 2]

        n_clusters = len(unique_clusters)
        noise_ratio = float(1.0 - (np.sum(non_noise) / n_total)) if n_total > 0 else 1.0
        sil = 0.0
        if n_clusters >= 2 and int(np.sum(non_noise)) > n_clusters:
            sil = float(silhouette_score(matrix[non_noise], labels[non_noise], metric="cosine"))

        return {
            "n_samples_active": float(n_total),
            "n_clusters": float(n_clusters),
            "noise_ratio": round(noise_ratio, 4),
            "coverage": round(1.0 - noise_ratio, 4),
            "silhouette_score": round(sil, 4),
            "mean_cluster_size": round(float(np.mean(sizes)), 2) if sizes else 0.0,
            "max_cluster_size": float(max(sizes)) if sizes else 0.0,
        }

    def _group_clusters(
        self, names: list[str], matrix: np.ndarray, labels: np.ndarray
    ) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[int, list[int]] = {}
        for idx, lbl in enumerate(labels):
            if int(lbl) == -1:
                continue
            grouped.setdefault(int(lbl), []).append(idx)

        clusters: dict[str, list[dict[str, Any]]] = {}
        for cid, idxs in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
            if len(idxs) < 2:
                continue
            centroid = np.mean(matrix[idxs], axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0.0:
                centroid = centroid / norm
            items = [
                {
                    "silver_filename": names[i],
                    "confidence": round(float(np.dot(matrix[i], centroid)), 4),
                }
                for i in idxs
            ]
            items.sort(key=lambda x: -float(str(x["confidence"])))
            clusters[f"cluster_{cid}"] = items
        return clusters

    def _log_clusters_artifact(self, clusters: dict[str, list[dict[str, Any]]]) -> None:
        if mlflow.active_run() is None:
            return
        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "clusters.json"
            json_path.write_text(json.dumps(clusters, ensure_ascii=False, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(json_path))

            html_content = self._render_html(clusters)
            html_path = Path(tmp_dir) / "clusters_preview.html"
            html_path.write_text(html_content, encoding="utf-8")
            mlflow.log_artifact(str(html_path))

            local_preview = Path("data/cache/clusters_preview.html")
            local_preview.parent.mkdir(parents=True, exist_ok=True)
            local_preview.write_text(html_content, encoding="utf-8")

    def _render_html(self, clusters: dict[str, list[dict[str, Any]]]) -> str:
        silver_abs = Path("data/silver").resolve()
        sections: list[str] = []
        for cid, items in clusters.items():
            cards: list[str] = []
            for item in items:
                fname = str(item["silver_filename"])
                conf = float(item["confidence"])
                src = f"file://{silver_abs / fname}"
                escaped = html.escape(fname)
                if fname.lower().endswith((".mp4", ".webm", ".mov")):
                    media_tag = f'<video src="{src}" controls muted preload="metadata"></video>'
                else:
                    media_tag = f'<img src="{src}" alt="{escaped}" loading="lazy">'
                cards.append(
                    f'<div class="card">{media_tag}<div class="meta">{escaped}<br>conf: {conf:.3f}</div></div>'
                )
            sections.append(f"<h2>{html.escape(cid)} ({len(items)})</h2><div class='grid'>{''.join(cards)}</div>")

        body = "\n".join(sections) if sections else "<p>No clusters found.</p>"
        return (
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<style>body{font-family:sans-serif;background:#111;color:#eee;padding:16px}"
            ".grid{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:24px}"
            ".card{width:200px;background:#1e1e1e;padding:8px;border-radius:8px}"
            "img,video{width:100%;height:160px;object-fit:contain;background:#000}"
            ".meta{font-size:12px;margin-top:6px;word-break:break-all;color:#bbb}</style>"
            f"</head><body><h1>Clusters ({self._algorithm}, {self._modality})</h1>{body}</body></html>"
        )

    def _print_clusters(self, clusters: dict[str, list[dict[str, Any]]]) -> None:
        log = logging.getLogger(__name__)
        log.info("Clusters (%s, %s): %d groups", self._algorithm, self._modality, len(clusters))
        for cid, items in list(clusters.items())[:15]:
            preview = ", ".join(f"{it['silver_filename']}({it['confidence']:.2f})" for it in items[:6])
            log.info("  %s (%d): %s", cid, len(items), preview)
