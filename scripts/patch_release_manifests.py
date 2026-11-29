"""Патчер и публикатор релизов GitHub с обновлением манифестов и README по схеме SemVer v1/v2."""

from __future__ import annotations

import io
import json
import logging
import os
import tarfile
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from meme_organizer.domain.preset_manifest import AppCompatibility, PresetManifest
from meme_organizer.export.bundle.release_publisher import GitHubReleasePublisher
from meme_organizer.export.generators.readme_generator import ReadmeGenerator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("patch_release_manifests")

RELEASE_CONFIG_MAP: dict[str, dict[str, Any]] = {
    "v1.0.0-mobile": {
        "asset_name": "meme-organizer-text-champion.tar.gz",
        "min_app_version": "2.0.0",
        "min_app_version_code": 2000000,
        "max_app_version": None,
        "max_app_version_code": None,
        "prerelease": False,
        "title": "Mobile Delivery Bundle: v1.0.0-mobile (Text Baseline)",
    },
    "v1.1.0-mobile": {
        "asset_name": "meme-organizer-text-champion.tar.gz",
        "min_app_version": "2.0.0",
        "min_app_version_code": 2000000,
        "max_app_version": None,
        "max_app_version_code": None,
        "prerelease": False,
        "title": "Mobile Delivery Bundle: v1.1.0-mobile (Text Champion)",
    },
    "v2.0.0-mobile": {
        "asset_name": "meme-organizer-multimodal-v3.tar.gz",
        "min_app_version": "2.0.0",
        "min_app_version_code": 2000000,
        "max_app_version": "2.0.0",
        "max_app_version_code": 2000000,
        "prerelease": False,
        "title": "Mobile Delivery Bundle: v2.0.0-mobile (Multimodal 4CH PP-OCR + GigaAM-CTC)",
    },
    "v2.1.0-mobile": {
        "asset_name": "meme-organizer-multimodal-v4.tar.gz",
        "min_app_version": "2.1.0",
        "min_app_version_code": 2001000,
        "max_app_version": None,
        "max_app_version_code": None,
        "prerelease": False,
        "title": "Mobile Delivery Bundle: v2.1.0-mobile (YOLO11n-Text Zero-OpenCV + GigaAM-CTC)",
    },
}


class ReleaseManifestPatcher:
    """Загружает, модифицирует manifest и README внутри tar.gz и публикует чистые релизы."""

    def __init__(self, token: str, repo: str = "alexo375/meme-organizer", cache_dir: Path | None = None) -> None:
        self.token = token.strip()
        self.repo = repo
        self.owner, self.repo_name = repo.split("/")
        self.cache_dir = cache_dir or Path(".cache/release_patcher")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.publisher = GitHubReleasePublisher(token=self.token, owner=self.owner, repo=self.repo_name)

    def patch_archive(self, src_tar: Path, dst_tar: Path, tag: str, config: dict[str, Any]) -> None:
        """Перепаковывает архив tar.gz, обновляя preset_manifest.json и README.md."""
        logger.info("Патчинг архива %s -> %s для тега %s...", src_tar.name, dst_tar.name, tag)
        compat = AppCompatibility(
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
                    manifest_data["release_tag"] = tag
                    manifest_data["compatibility"] = compat.model_dump()
                    manifest_obj = PresetManifest.model_validate(manifest_data)
                    new_bytes = manifest_obj.model_dump_json(indent=2).encode("utf-8")

                    new_member = tarfile.TarInfo(name=member.name)
                    new_member.size = len(new_bytes)
                    new_member.mtime = member.mtime
                    new_member.mode = member.mode
                    dst.addfile(new_member, io.BytesIO(new_bytes))
                elif member.name.endswith("README.md"):
                    # We will regenerate README below once manifest is parsed
                    continue
                else:
                    dst.addfile(member, src.extractfile(member))

            if manifest_obj:
                readme_text = ReadmeGenerator.generate(manifest_obj)
                readme_bytes = readme_text.encode("utf-8")
                # find prefix
                root_prefix = dst_tar.stem.replace(".tar", "")
                for m in src.getmembers():
                    if m.name.endswith("README.md"):
                        root_prefix = m.name
                        break
                readme_member = tarfile.TarInfo(name=root_prefix)
                readme_member.size = len(readme_bytes)
                readme_member.mtime = 1795937651
                readme_member.mode = 0o644
                dst.addfile(readme_member, io.BytesIO(readme_bytes))

    def process_all(self, local_dist_dir: Path) -> None:
        """Публикует все релизы с пропатченными манифестами и README."""
        for tag, conf in RELEASE_CONFIG_MAP.items():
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

            logger.info("Публикация релиза %s на GitHub...", tag)
            self.publisher.publish(
                tag=tag,
                files=[final_tar, final_sums],
                title=conf["title"],
                prerelease=conf["prerelease"],
            )
            logger.info("Релиз %s успешно опубликован!", tag)


def main() -> None:
    load_dotenv()
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        raise ValueError("GITHUB_TOKEN не найден в окружении или .env")

    patcher = ReleaseManifestPatcher(token=token)
    patcher.process_all(local_dist_dir=Path("dist/mobile_bundle"))


if __name__ == "__main__":
    main()
