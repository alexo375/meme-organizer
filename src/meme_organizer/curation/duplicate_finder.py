"""Duplicate detection helpers for the curation UI."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse.csgraph import connected_components

if TYPE_CHECKING:
    from meme_organizer.schemas.curation import CuratedRecord


class DuplicateFinder:
    """Finds duplicate candidate groups by visual similarity, file_hash, or normalized text."""

    def __init__(self, db_path: Path = Path("data/cache/embeddings.db")) -> None:
        self._db_path = db_path

    _EMBEDDING_MODES: dict[str, tuple[str, str]] = {
        "visual": ("visual", "dinov2-small"),
        "audio": ("audio", "ast-audioset"),
        "asr": ("asr", "gigaam-v3-e5-small"),
        "ocr": ("ocr", "yolo11n-ppocrv5-e5-small"),
    }

    def find(
        self,
        records: list[CuratedRecord],
        mode: str = "visual",
        threshold: float = 0.85,
    ) -> list[dict[str, Any]]:
        """Return duplicate groups sorted by size descending."""
        if mode == "hash":
            return self._group_by_key(records, lambda r: r.file_hash)
        if mode == "text":
            return self._group_by_key(
                records,
                lambda r: " ".join(f"{r.user_caption} {r.transcript_or_text}".lower().split()),
            )
        modality, model_id = self._EMBEDDING_MODES.get(mode, ("visual", "dinov2-small"))
        return self._find_by_embedding(records, modality=modality, model_id=model_id, threshold=threshold)

    def _group_by_key(self, records: list[CuratedRecord], key_fn: Any) -> list[dict[str, Any]]:
        buckets: dict[str, list[CuratedRecord]] = {}
        for rec in records:
            key = str(key_fn(rec)).strip()
            if key:
                buckets.setdefault(key, []).append(rec)

        groups: list[dict[str, Any]] = []
        for idx, (_, items) in enumerate(sorted(buckets.items(), key=lambda kv: -len(kv[1]))):
            if len(items) < 2:
                continue
            groups.append(
                {
                    "group_id": f"dup_{idx}",
                    "items": [self._serialize(r, 1.0) for r in items],
                }
            )
        return groups

    def _find_by_embedding(
        self, records: list[CuratedRecord], modality: str, model_id: str, threshold: float
    ) -> list[dict[str, Any]]:
        if not self._db_path.exists():
            return []

        by_hash = {r.file_hash: r for r in records}
        with sqlite3.connect(self._db_path) as conn:
            rows = conn.execute(
                "SELECT file_hash, dim, vector FROM embeddings WHERE modality = ? AND model_id = ?",
                (modality, model_id),
            ).fetchall()

        matched_records: list[CuratedRecord] = []
        vectors: list[np.ndarray] = []
        for file_hash, dim, blob in rows:
            rec = by_hash.get(str(file_hash))
            if rec is None:
                continue
            matched_records.append(rec)
            vectors.append(np.frombuffer(blob, dtype=np.float32, count=int(dim)).copy())

        if len(vectors) < 2:
            return []

        matrix = np.vstack(vectors)
        sim = matrix @ matrix.T
        adj = (sim >= threshold).astype(np.int8)
        np.fill_diagonal(adj, 0)
        _, labels = connected_components(adj, directed=False)

        grouped: dict[int, list[int]] = {}
        for idx, lbl in enumerate(labels):
            grouped.setdefault(int(lbl), []).append(idx)

        groups: list[dict[str, Any]] = []
        for cid, idxs in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
            if len(idxs) < 2:
                continue
            centroid = np.mean(matrix[idxs], axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0.0:
                centroid = centroid / norm
            items = [
                self._serialize(matched_records[i], round(float(np.dot(matrix[i], centroid)), 4))
                for i in idxs
            ]
            items.sort(key=lambda x: -float(x["similarity"]))
            groups.append({"group_id": f"vis_{cid}", "items": items})
        return groups

    def _serialize(self, rec: CuratedRecord, similarity: float) -> dict[str, Any]:
        return {
            "file_hash": rec.file_hash,
            "silver_filename": rec.silver_filename,
            "media_type": rec.media_type,
            "width": rec.width,
            "height": rec.height,
            "status": rec.status.value,
            "similarity": similarity,
        }
