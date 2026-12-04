"""Enrich gold_dataset.jsonl and data/silver/ from a mobile debug export."""

from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
from pathlib import Path
from typing import Any

import cv2
from PIL import Image

DEFAULT_GOLD_PATH = Path("data/gold/gold_dataset.jsonl")
DEFAULT_SILVER_DIR = Path("data/silver")


class GoldDatasetEnricher:
    """Deduplicates debug export records against gold_dataset.jsonl and appends new ones."""

    def __init__(self, gold_path: Path, silver_dir: Path) -> None:
        self._gold_path = gold_path
        self._silver_dir = silver_dir

    def enrich(self, export_dir: Path) -> tuple[int, int]:
        """Append new memes from export_dir to gold_path. Returns (added, skipped)."""
        existing_hashes = self._load_existing_hashes()
        ocr_by_hash = self._load_ocr_by_hash(export_dir / "ocr_text.jsonl")
        memes = self._load_jsonl(export_dir / "memes.jsonl")
        media_dir = export_dir / "media"

        self._silver_dir.mkdir(parents=True, exist_ok=True)
        added = 0
        skipped = 0

        with self._gold_path.open("a", encoding="utf-8") as gold_file:
            for item in memes:
                file_hash = str(item.get("file_hash", "")).strip()
                if not file_hash or file_hash in existing_hashes or not item.get("included", True):
                    skipped += 1
                    continue

                source_media = media_dir / file_hash
                if not source_media.is_file():
                    skipped += 1
                    continue

                record = self._build_record(item, source_media, ocr_by_hash.get(file_hash, ""))
                gold_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                existing_hashes.add(file_hash)
                added += 1

        return added, skipped

    def _load_existing_hashes(self) -> set[str]:
        if not self._gold_path.exists():
            return set()
        return {
            str(row["file_hash"])
            for row in self._load_jsonl(self._gold_path)
            if "file_hash" in row
        }

    def _load_ocr_by_hash(self, ocr_path: Path) -> dict[str, str]:
        grouped: dict[str, list[str]] = {}
        for row in self._load_jsonl(ocr_path):
            file_hash = str(row.get("file_hash", "")).strip()
            text = str(row.get("text", "")).strip()
            if file_hash and text:
                grouped.setdefault(file_hash, []).append(text)
        return {k: " ".join(v) for k, v in grouped.items()}

    def _load_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows

    def _build_record(
        self,
        item: dict[str, Any],
        source_media: Path,
        transcript_or_text: str,
    ) -> dict[str, Any]:
        file_hash = str(item["file_hash"])
        original_filename = str(item.get("file_name", file_hash))
        mime_type = str(item.get("mime_type", ""))
        media_type = "video" if mime_type.startswith("video/") else "image"
        ext = self._resolve_extension(mime_type, original_filename)
        silver_filename = f"{file_hash}{ext}"

        target_media = self._silver_dir / silver_filename
        if not target_media.exists():
            shutil.copy2(source_media, target_media)

        width, height, duration_ms = self._probe_media(target_media, media_type)
        return {
            "file_hash": file_hash,
            "silver_filename": silver_filename,
            "original_filename": original_filename,
            "media_type": media_type,
            "duration_ms": duration_ms,
            "width": width,
            "height": height,
            "user_caption": "",
            "rich_description": "",
            "tags": [],
            "transcript_or_text": transcript_or_text,
            "queries": [],
            "status": "unprocessed",
            "notes": "",
        }

    def _resolve_extension(self, mime_type: str, original_filename: str) -> str:
        suffix = Path(original_filename).suffix.lower()
        if suffix:
            return suffix
        guessed = mimetypes.guess_extension(mime_type)
        return guessed if guessed else ".bin"

    def _probe_media(self, path: Path, media_type: str) -> tuple[int | None, int | None, int | None]:
        if media_type == "video":
            cap = cv2.VideoCapture(str(path))
            try:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                duration_ms = int((frames / fps) * 1000) if fps > 0 and frames > 0 else None
                return width, height, duration_ms
            finally:
                cap.release()

        with Image.open(path) as img:
            width, height = img.size
        return width, height, None


def main() -> None:
    """CLI entry point for gold dataset enrichment."""
    parser = argparse.ArgumentParser(description="Enrich gold_dataset.jsonl from debug export.")
    parser.add_argument("--export-dir", type=Path, required=True, help="Path to debug export dir.")
    parser.add_argument("--gold-path", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--silver-dir", type=Path, default=DEFAULT_SILVER_DIR)
    args = parser.parse_args()

    enricher = GoldDatasetEnricher(gold_path=args.gold_path, silver_dir=args.silver_dir)
    added, skipped = enricher.enrich(args.export_dir)
    print(f"Enrichment complete: added={added}, skipped={skipped}")


if __name__ == "__main__":
    main()
