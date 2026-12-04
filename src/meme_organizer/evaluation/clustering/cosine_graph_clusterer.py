"""Shared cosine-similarity graph clustering and centroid confidence helper."""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components


class CosineGraphClusterer:
    """Clusters L2-normalized vectors via connected components on sim >= threshold."""

    @staticmethod
    def fit_predict(matrix: np.ndarray, threshold: float, min_cluster_size: int = 2) -> np.ndarray:
        """Return integer cluster labels (-1 for noise/singletons)."""
        if len(matrix) < min_cluster_size:
            return np.full(len(matrix), -1, dtype=np.int64)
        sim = matrix @ matrix.T
        adj = (sim >= threshold).astype(np.int8)
        np.fill_diagonal(adj, 0)
        _, comp_labels = connected_components(adj, directed=False)
        counts = np.bincount(comp_labels)
        return np.asarray(
            [int(c) if counts[c] >= min_cluster_size else -1 for c in comp_labels],
            dtype=np.int64,
        )

    @staticmethod
    def group_with_confidence(
        matrix: np.ndarray,
        labels: np.ndarray,
        min_cluster_size: int = 2,
    ) -> list[tuple[int, list[tuple[int, float]]]]:
        """Group indices by cluster label with cosine similarity to cluster centroid."""
        grouped: dict[int, list[int]] = {}
        for idx, lbl in enumerate(labels):
            if int(lbl) == -1:
                continue
            grouped.setdefault(int(lbl), []).append(idx)

        result: list[tuple[int, list[tuple[int, float]]]] = []
        for cid, idxs in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
            if len(idxs) < min_cluster_size:
                continue
            centroid = np.mean(matrix[idxs], axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0.0:
                centroid = centroid / norm
            scored = [(i, round(float(np.dot(matrix[i], centroid)), 4)) for i in idxs]
            scored.sort(key=lambda x: -x[1])
            result.append((cid, scored))
        return result
