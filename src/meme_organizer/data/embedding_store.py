"""SQLite-backed store for incremental multimodal embeddings."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

DEFAULT_EMBEDDINGS_DB = Path("data/cache/embeddings.db")


class EmbeddingStore:
    """Stores and retrieves L2-normalized float32 embeddings keyed by (file_hash, modality, model_id)."""

    def __init__(self, db_path: Path = DEFAULT_EMBEDDINGS_DB) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    file_hash TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (file_hash, modality, model_id)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_embeddings_modality_model
                ON embeddings (modality, model_id)
                """
            )

    def missing_hashes(self, file_hashes: list[str], modality: str, model_id: str) -> list[str]:
        """Return file_hashes not yet stored for the given modality and model_id."""
        if not file_hashes:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT file_hash FROM embeddings WHERE modality = ? AND model_id = ?",
                (modality, model_id),
            ).fetchall()
        existing = {row[0] for row in rows}
        return [h for h in file_hashes if h not in existing]

    def put_batch(self, items: dict[str, np.ndarray], modality: str, model_id: str) -> int:
        """Store float32 vectors in a single transaction. Returns number of written rows."""
        if not items:
            return 0
        now_iso = datetime.now(UTC).isoformat()
        payload: list[tuple[str, str, str, int, bytes, str]] = []
        for file_hash, vec in items.items():
            arr = np.asarray(vec, dtype=np.float32).ravel()
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                arr = arr / norm
            payload.append((file_hash, modality, model_id, int(arr.shape[0]), arr.tobytes(), now_iso))

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings (file_hash, modality, model_id, dim, vector, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
        return len(payload)

    def get_matrix(
        self, file_hashes: list[str], modality: str, model_id: str
    ) -> tuple[list[str], np.ndarray]:
        """Load vectors in the order of file_hashes. Returns (found_hashes, (N, D) float32 array)."""
        if not file_hashes:
            return [], np.empty((0, 0), dtype=np.float32)

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT file_hash, dim, vector FROM embeddings WHERE modality = ? AND model_id = ?",
                (modality, model_id),
            ).fetchall()

        by_hash = {row[0]: (int(row[1]), row[2]) for row in rows}
        found_hashes: list[str] = []
        vectors: list[np.ndarray] = []
        for file_hash in file_hashes:
            entry = by_hash.get(file_hash)
            if entry is None:
                continue
            dim, blob = entry
            vectors.append(np.frombuffer(blob, dtype=np.float32, count=dim).copy())
            found_hashes.append(file_hash)

        if not vectors:
            return [], np.empty((0, 0), dtype=np.float32)
        return found_hashes, np.vstack(vectors)

    def list_models(self) -> list[tuple[str, str, int]]:
        """Return (modality, model_id, count) for all cached embeddings."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT modality, model_id, COUNT(*)
                FROM embeddings
                GROUP BY modality, model_id
                ORDER BY modality, model_id
                """
            ).fetchall()
        return [(str(r[0]), str(r[1]), int(r[2])) for r in rows]
