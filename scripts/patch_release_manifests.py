"""Патчер и публикатор релизов GitHub с обновлением манифестов, compatibility.json и README по схеме SemVer."""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import tarfile
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from meme_organizer.domain.preset_manifest import (
    PresetManifest,
    ReleaseCompatibility,
)
from meme_organizer.export.bundle.release_publisher import GitHubReleasePublisher
from meme_organizer.export.generators.readme_generator import ReadmeGenerator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("patch_release_manifests")

RELEASE_CONFIG_MAP: dict[str, dict[str, Any]] = {
    "v1.0.0-mobile": {
        "profile_id": "text-champion",
        "asset_name": "meme-organizer-text-champion.tar.gz",
        "min_app_version": "2.0.0",
        "min_app_version_code": 2000000,
        "max_app_version": None,
        "max_app_version_code": None,
        "prerelease": False,
        "title": "Mobile Delivery Bundle: v1.0.0-mobile (Text Baseline)",
    },
    "v1.1.0-mobile": {
        "profile_id": "text-champion",
        "asset_name": "meme-organizer-text-champion.tar.gz",
        "min_app_version": "2.0.0",
        "min_app_version_code": 2000000,
        "max_app_version": None,
        "max_app_version_code": None,
        "prerelease": False,
        "title": "Mobile Delivery Bundle: v1.1.0-mobile (Text Champion)",
    },
    "v2.0.0-mobile": {
        "profile_id": "multimodal-v3",
        "asset_name": "meme-organizer-multimodal-v3.tar.gz",
        "min_app_version": "2.0.0",
        "min_app_version_code": 2000000,
        "max_app_version": "2.0.0",
        "max_app_version_code": 2000000,
        "prerelease": False,
        "title": "Mobile Delivery Bundle: v2.0.0-mobile (Multimodal 4CH PP-OCR + GigaAM-CTC)",
    },
    "v2.1.0-mobile": {
        "profile_id": "multimodal-v4",
        "asset_name": "meme-organizer-multimodal-v4.tar.gz",
        "min_app_version": "2.1.0",
        "min_app_version_code": 2001000,
        "max_app_version": None,
        "max_app_version_code": None,
        "prerelease": False,
        "title": "Mobile Delivery Bundle: v2.1.0-mobile (YOLO11n-Text Zero-OpenCV + GigaAM-CTC)",
    },
    "v3.0.0-mobile": {
        "profile_id": "multimodal-v5",
        "asset_name": "meme-organizer-multimodal-v5.tar.gz",
        "min_app_version": "3.0.0",
        "min_app_version_code": 3000000,
        "max_app_version": None,
        "max_app_version_code": None,
        "prerelease": False,
        "title": "Mobile Delivery Bundle: v3.0.0-mobile (OCR Line Clustering + PP-OCRv5 Overhaul)",
    },
    "v3.1.0-mobile": {
        "profile_id": "mobile-v3.1.0",
        "asset_name": "meme-organizer-mobile-v3.1.0.tar.gz",
        "min_app_version": "3.0.0",
        "min_app_version_code": 3000000,
        "max_app_version": None,
        "max_app_version_code": None,
        "prerelease": False,
        "title": "Mobile Delivery Bundle: v3.1.0-mobile (GigaAM-v3 E2E CTC INT8 ASR)",
    },
}


class ReleaseManifestPatcher:
    """Загружает, модифицирует manifest и README внутри tar.gz и публикует compatibility.json."""

    def __init__(self, token: str, repo: str = "alexo375/meme-organizer", cache_dir: Path | None = None) -> None:
        self.token = token.strip()
        self.repo = repo
        self.owner, self.repo_name = repo.split("/")
        self.cache_dir = cache_dir or Path(".cache/release_patcher")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.publisher = GitHubReleasePublisher(token=self.token, owner=self.owner, repo=self.repo_name)

    def patch_archive(self, src_tar: Path, dst_tar: Path, tag: str, config: dict[str, Any]) -> None:
        """Перепаковывает архив tar.gz, обновляя preset_manifest.json, compatibility.json и README.md."""
        logger.info("Патчинг архива %s -> %s для тега %s...", src_tar.name, dst_tar.name, tag)
        compat_spec = ReleaseCompatibility(
            schema_version="1.2.0",
            release_tag=tag,
            profile_id=config["profile_id"],
            asset_name=config["asset_name"],
            min_app_version=config["min_app_version"],
            min_app_version_code=config["min_app_version_code"],
            max_app_version=config["max_app_version"],
            max_app_version_code=config["max_app_version_code"],
        )

        with tarfile.open(src_tar, "r:gz") as src, tarfile.open(dst_tar, "w:gz") as dst:
            manifest_obj: PresetManifest | None = None
            for member in src.getmembers():
                if member.name.endswith("preset_manifest.json"):
                    extracted = src.extractfile(member)
                    if extracted is None:
                        continue
                    manifest_data = json.load(extracted)
                    manifest_data["schema_version"] = "1.2.0"
                    manifest_data.pop("release_tag", None)
                    manifest_data.pop("compatibility", None)
                    manifest_obj = PresetManifest.model_validate(manifest_data)
                    new_bytes = manifest_obj.model_dump_json(indent=2).encode("utf-8")

                    new_member = tarfile.TarInfo(name=member.name)
                    new_member.size = len(new_bytes)
                    new_member.mtime = member.mtime
                    new_member.mode = member.mode
                    dst.addfile(new_member, io.BytesIO(new_bytes))
                elif member.name.endswith("compatibility.json"):
                    compat_bytes = (compat_spec.model_dump_json(indent=2) + "\n").encode("utf-8")
                    compat_member = tarfile.TarInfo(name=member.name)
                    compat_member.size = len(compat_bytes)
                    compat_member.mtime = member.mtime
                    compat_member.mode = member.mode
                    dst.addfile(compat_member, io.BytesIO(compat_bytes))
                elif member.name.endswith("README.md"):
                    continue
                else:
                    dst.addfile(member, src.extractfile(member))

            if manifest_obj:
                readme_text = ReadmeGenerator.generate(manifest_obj)
                readme_bytes = readme_text.encode("utf-8")
                root_prefix = f"{dst_tar.stem.replace('.tar', '')}/README.md"
                for m in src.getmembers():
                    if m.name.endswith("README.md"):
                        root_prefix = m.name
                        break
                readme_member = tarfile.TarInfo(name=root_prefix)
                readme_member.size = len(readme_bytes)
                readme_member.mtime = 1795937651
                readme_member.mode = 0o644
                dst.addfile(readme_member, io.BytesIO(readme_bytes))

    def _build_compatibility_file(self, tag: str, conf: dict[str, Any]) -> Path:
        compat_spec = ReleaseCompatibility(
            schema_version="1.2.0",
            release_tag=tag,
            profile_id=conf.get("profile_id"),
            asset_name=conf["asset_name"],
            min_app_version=conf["min_app_version"],
            min_app_version_code=conf["min_app_version_code"],
            max_app_version=conf["max_app_version"],
            max_app_version_code=conf["max_app_version_code"],
        )
        compat_path = self.cache_dir / "compatibility.json"
        compat_path.write_text(compat_spec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return compat_path

    def process_all(
        self,
        local_dist_dir: Path,
        target_tags: list[str] | None = None,
        compatibility_only: bool = False,
    ) -> None:
        """Публикует релизы с compatibility.json (опционально без перезаливки больших архивов)."""
        selected_tags = target_tags or list(RELEASE_CONFIG_MAP.keys())
        for tag in selected_tags:
            conf = RELEASE_CONFIG_MAP[tag]
            compat_path = self._build_compatibility_file(tag, conf)

            if compatibility_only:
                logger.info("Загрузка только compatibility.json для релиза %s...", tag)
                self.publisher.publish(
                    tag=tag,
                    files=[compat_path],
                    title=conf["title"],
                    prerelease=conf["prerelease"],
                )
                logger.info("compatibility.json для %s загружен!", tag)
                continue

            asset_name = conf["asset_name"]
            src_archive = local_dist_dir / asset_name
            if not src_archive.exists():
                logger.error("Архив %s не найден в %s", asset_name, local_dist_dir)
                continue

            patched_archive = self.cache_dir / f"patched_{tag}_{asset_name}"
            self.patch_archive(src_archive, patched_archive, tag, conf)

            final_tar = self.cache_dir / asset_name
            final_sums = self.cache_dir / "SHA256SUMS.txt"
            if final_tar.exists():
                final_tar.unlink()
            if final_sums.exists():
                final_sums.unlink()

            patched_archive.rename(final_tar)
            self.publisher.write_sha256sums(final_tar, output_path=final_sums)
            final_compat = self._build_compatibility_file(tag, conf)

            logger.info("Публикация релиза %s на GitHub...", tag)
            self.publisher.publish(
                tag=tag,
                files=[final_tar, final_sums, final_compat],
                title=conf["title"],
                prerelease=conf["prerelease"],
            )
            logger.info("Релиз %s успешно опубликован!", tag)


def main() -> None:
    parser = argparse.ArgumentParser(description="Обновление релизных манифестов и compatibility.json на GitHub.")
    parser.add_argument(
        "--tags",
        nargs="*",
        default=None,
        choices=list(RELEASE_CONFIG_MAP.keys()),
        help="Список тегов для обработки (по умолчанию: все)",
    )
    parser.add_argument(
        "--compatibility-only",
        action="store_true",
        help="Загрузить только compatibility.json без перепаковки и перезагрузки tar.gz",
    )
    args = parser.parse_args()

    load_dotenv()
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        raise ValueError("GITHUB_TOKEN не найден в окружении или .env")

    patcher = ReleaseManifestPatcher(token=token)
    patcher.process_all(
        local_dist_dir=Path("dist/mobile_bundle"),
        target_tags=args.tags,
        compatibility_only=args.compatibility_only,
    )


if __name__ == "__main__":
    main()
