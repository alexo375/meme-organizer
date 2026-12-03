"""Incremental CLI for populating data/cache/embeddings.db from gold_dataset.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from meme_organizer.data.embedding_store import DEFAULT_EMBEDDINGS_DB, EmbeddingStore

if TYPE_CHECKING:
    from meme_organizer.data.modality_extractor import ModalityExtractor

DEFAULT_GOLD_PATH = Path("data/gold/gold_dataset.jsonl")


class EmbeddingPreparer:
    """Runs a ModalityExtractor incrementally on records missing from EmbeddingStore."""

    def __init__(self, store: EmbeddingStore, gold_path: Path = DEFAULT_GOLD_PATH) -> None:
        self._store = store
        self._gold_path = gold_path

    def load_records(self) -> list[dict[str, Any]]:
        """Load dataset records from gold_path."""
        if not self._gold_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with self._gold_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows

    def prepare(self, extractor: ModalityExtractor) -> int:
        """Compute and store embeddings only for missing file_hashes. Returns count written."""
        records = self.load_records()
        all_hashes = [str(r["file_hash"]) for r in records if "file_hash" in r]
        missing = set(self._store.missing_hashes(all_hashes, extractor.modality, extractor.model_id))
        if not missing:
            return 0
        pending_records = [r for r in records if str(r.get("file_hash", "")) in missing]
        vectors = extractor.extract(pending_records)
        return self._store.put_batch(vectors, extractor.modality, extractor.model_id)


def main() -> None:
    """CLI entry point for inspecting cached embeddings."""
    parser = argparse.ArgumentParser(description="Inspect or prepare cached embeddings.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_EMBEDDINGS_DB)
    parser.add_argument("--list", action="store_true", help="List cached (modality, model_id, count).")
    args = parser.parse_args()

    store = EmbeddingStore(db_path=args.db_path)
    if args.list:
        for modality, model_id, count in store.list_models():
            print(f"{modality}\t{model_id}\t{count}")


if __name__ == "__main__":
    main()
