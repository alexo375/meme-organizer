#!/usr/bin/env python3
"""Full incremental embedding reindex across all memes without MLflow tracking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tqdm import tqdm

from meme_organizer.data.asr_embedding_extractor import AsrEmbeddingExtractor
from meme_organizer.data.audio_embedding_extractor import AudioEmbeddingExtractor
from meme_organizer.data.embedding_store import DEFAULT_EMBEDDINGS_DB, EmbeddingStore
from meme_organizer.data.ocr_embedding_extractor import OcrEmbeddingExtractor
from meme_organizer.data.text_embedding_extractor import TextEmbeddingExtractor
from meme_organizer.data.visual_embedding_extractor import VisualEmbeddingExtractor

if TYPE_CHECKING:
    from meme_organizer.data.modality_extractor import ModalityExtractor

DEFAULT_GOLD_PATH = Path("data/gold/gold_dataset.jsonl")


class EmbeddingReindexer:
    """Reindexes all dataset records across registered modality extractors with tqdm progress."""

    def __init__(
        self,
        store: EmbeddingStore,
        gold_path: Path = DEFAULT_GOLD_PATH,
        batch_size: int = 32,
    ) -> None:
        self._store = store
        self._gold_path = gold_path
        self._batch_size = batch_size

    def load_records(self) -> list[dict[str, Any]]:
        """Load all meme records from gold_path."""
        if not self._gold_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with self._gold_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows

    def reindex_extractor(self, extractor: ModalityExtractor, *, force: bool = False) -> int:
        """Compute and store embeddings for one extractor in batches. Returns written count."""
        records = self.load_records()
        all_hashes = [str(r["file_hash"]) for r in records if "file_hash" in r]
        target_hashes = (
            set(all_hashes)
            if force
            else set(self._store.missing_hashes(all_hashes, extractor.modality, extractor.model_id))
        )
        pending = [r for r in records if str(r.get("file_hash", "")) in target_hashes]
        if not pending:
            return 0

        written = 0
        desc = f"{extractor.modality}:{extractor.model_id}"
        with tqdm(total=len(pending), desc=desc, unit="meme") as pbar:
            for start in range(0, len(pending), self._batch_size):
                batch = pending[start : start + self._batch_size]
                vectors = extractor.extract(batch)
                written += self._store.put_batch(vectors, extractor.modality, extractor.model_id)
                pbar.update(len(batch))
        return written


def build_default_extractors() -> list[ModalityExtractor]:
    """Return active modality extractors for full reindex."""
    shared_encoder = TextEmbeddingExtractor()
    return [
        OcrEmbeddingExtractor(text_encoder=shared_encoder),
        AsrEmbeddingExtractor(text_encoder=shared_encoder),
        VisualEmbeddingExtractor(),
        AudioEmbeddingExtractor(),
    ]


def main() -> None:
    """CLI entry point for full embedding reindex."""
    parser = argparse.ArgumentParser(description="Reindex all meme embeddings into SQLite cache.")
    parser.add_argument("--gold-path", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_EMBEDDINGS_DB)
    parser.add_argument("--modality", type=str, default=None, help="Filter to a single modality.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--force", action="store_true", help="Recompute all embeddings.")
    args = parser.parse_args()

    store = EmbeddingStore(db_path=args.db_path)
    reindexer = EmbeddingReindexer(store=store, gold_path=args.gold_path, batch_size=args.batch_size)
    extractors = build_default_extractors()
    if args.modality:
        extractors = [e for e in extractors if e.modality == args.modality]

    if not extractors:
        print("No modality extractors registered yet. Cached models:")
        for modality, model_id, count in store.list_models():
            print(f"  {modality}\t{model_id}\t{count}")
        return

    for extractor in extractors:
        added = reindexer.reindex_extractor(extractor, force=args.force)
        print(f"{extractor.modality}:{extractor.model_id} -> added={added}")


if __name__ == "__main__":
    main()
