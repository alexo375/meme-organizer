"""Сборщик мобильного пакета поставки (ONNX INT8, токенизатор, манифест, smoke-тесты, README)."""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
import tarfile
from typing import TYPE_CHECKING

import onnxruntime

from meme_organizer.config import AppConfig
from meme_organizer.domain.preset_manifest import (
    BundleProvenance,
    ComponentSpec,
    HybridScoringConfig,
    PresetManifest,
    ReleaseCompatibility,
    TokenizerSpec,
)
from meme_organizer.export.bundle.bundle_model_loader import BundleModelLoader
from meme_organizer.export.bundle.bundle_profiles import PROFILES, ModelBundleProfile
from meme_organizer.export.bundle.multimodal_bundle_packager import MultimodalBundlePackager
from meme_organizer.export.bundle.smoke_pack_verifier import SmokePackVerifier
from meme_organizer.export.generators.readme_generator import ReadmeGenerator
from meme_organizer.export.generators.smoke_test_generator import SmokeTestGenerator
from meme_organizer.export.onnx.onnx_bundle_evaluator import OnnxBundleEvaluator
from meme_organizer.export.onnx.onnx_exporter import OnnxExporter
from meme_organizer.export.onnx.onnx_quantizer import OnnxQuantizer

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)


class MobileBundleBuilder:
    """Оркестратор сборки и упаковки мобильного бандла."""

    def __init__(
        self,
        profile: ModelBundleProfile,
        work_dir: Path,
        run_full_eval: bool = True,
        model_loader: BundleModelLoader | None = None,
        evaluator: OnnxBundleEvaluator | None = None,
    ) -> None:
        """Инициализирует сборщик бандла с явным внедрением зависимостей."""
        self.profile = profile
        self.work_dir = work_dir
        self.run_full_eval = run_full_eval
        self.bundle_dir = work_dir / f"meme-organizer-{profile.profile_id}"
        self.model_loader = model_loader or BundleModelLoader()
        self.evaluator = evaluator or OnnxBundleEvaluator()

    def build(self, output_tar: Path | None = None, release_tag: str | None = None) -> Path:
        """Выполняет полный цикл сборки, оценки и архивации мобильного бандла.

        Вход: опциональный путь к tar.gz и тег релиза.
        Выход: путь к собранному архиву tar.gz.
        """
        if self.bundle_dir.exists():
            shutil.rmtree(self.bundle_dir)
        self.bundle_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=== Запуск сборки Mobile Bundle: %s ===", self.profile.profile_id)
        config = AppConfig()

        model, tokenizer = self.model_loader.load_or_train(self.profile, config)

        logger.info("Экспорт FP32 ONNX с in-graph Mean-Pooling & L2 Norm...")
        fp32_onnx_path = OnnxExporter.export_to_fp32_onnx(
            model=model,
            tokenizer=tokenizer,
            output_dir=self.bundle_dir,
            base_name="text_encoder",
            max_length=self.profile.max_length,
            include_pooling=True,
            overwrite=True,
        )

        onnx_model_path = OnnxQuantizer.quantize_dynamic_int8(
            fp32_onnx_path=fp32_onnx_path,
            int8_onnx_path=self.bundle_dir / "text_encoder_int8.onnx",
            cleanup_fp32=True,
        )

        tokenizer_dir = self.bundle_dir / "tokenizer"
        logger.info("Экспорт файлов токенизатора в %s...", tokenizer_dir)
        OnnxExporter.export_tokenizer_assets(tokenizer, tokenizer_dir)

        session = onnxruntime.InferenceSession(str(onnx_model_path), providers=["CPUExecutionProvider"])
        mean_cos, max_diff = self.evaluator.verify_pytorch_onnx_parity(self.profile, model, tokenizer, session)
        logger.info(
            "Паритет PyTorch FP32 <-> ONNX INT8: mean_cosine=%.5f, max_abs_diff=%.5f",
            mean_cos,
            max_diff,
        )

        dense_weight = self.profile.dense_weight
        bm25_weight = self.profile.bm25_weight
        eval_metrics: dict[str, float] = {}

        if self.run_full_eval:
            dense_weight, bm25_weight, eval_metrics = self.evaluator.evaluate_and_calibrate_hybrid(
                profile=self.profile,
                session=session,
                tokenizer=tokenizer,
                config=config,
            )

        logger.info("Генерация Smoke-Test Pack для тестирования паритета на Android...")
        smoke_pack = SmokeTestGenerator.generate(
            onnx_session=session,
            tokenizer=tokenizer,
            model_name=self.profile.model_name,
            embedding_dim=self.profile.embedding_dim,
            query_prefix=self.profile.query_prefix,
            passage_prefix=self.profile.passage_prefix,
            max_length=self.profile.max_length,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
        )
        smoke_path = self.bundle_dir / "smoke_test_pack.json"
        with open(smoke_path, "w", encoding="utf-8") as f:
            f.write(smoke_pack.model_dump_json(indent=2))

        components: list[ComponentSpec] = [self._build_text_encoder_spec(onnx_model_path)]
        if isinstance(self.profile.extra_metadata.get("domains"), dict):
            packager = MultimodalBundlePackager(self.bundle_dir, self.profile)
            components.extend(packager.bundle_assets(config))
            packager.append_smoke_tests()
            SmokePackVerifier(self.bundle_dir).verify_all()

        updated_hashes = self._normalize_onnx_ir()
        components = [
            spec.model_copy(update={"sha256": updated_hashes[spec.path]}) if spec.path in updated_hashes else spec
            for spec in components
        ]
        logger.info("Генерация preset_manifest.json...")
        provenance = BundleProvenance(
            git_commit=self._get_git_commit(),
            dataset_path=str(config.gold_dataset_path),
            splits_path=str(config.splits_path),
            onnx_sha256=components[0].sha256,
            pytorch_onnx_mean_cosine_similarity=round(mean_cos, 5),
            pytorch_onnx_max_abs_diff=round(max_diff, 5),
            evaluated_onnx_test_metrics=eval_metrics,
        )
        tokenizer_spec = TokenizerSpec(
            max_length=self.profile.max_length,
            special_token_ids={
                "bos": int(tokenizer.bos_token_id or 0),
                "pad": int(tokenizer.pad_token_id or 1),
                "eos": int(tokenizer.eos_token_id or 2),
                "unk": int(tokenizer.unk_token_id or 3),
            },
        )
        manifest_metadata = {**self.profile.extra_metadata}

        manifest = PresetManifest(
            schema_version=self.profile.schema_version,
            model_name=self.profile.model_name,
            model_file="text_encoder_int8.onnx",
            embedding_dimension=self.profile.embedding_dim,
            max_sequence_length=self.profile.max_length,
            prefixes={
                "query": self.profile.query_prefix,
                "passage": self.profile.passage_prefix,
            },
            tokenizer=tokenizer_spec,
            hybrid_scoring=HybridScoringConfig(
                dense_weight=round(dense_weight, 4),
                bm25_weight=round(bm25_weight, 4),
                formula=f"{round(dense_weight, 4)} * minmax(cosine_similarity) + {round(bm25_weight, 4)} * minmax(bm25_score)",
            ),
            provenance=provenance,
            components=components,
            metadata=manifest_metadata,
        )
        resolved_tar = output_tar or (self.work_dir / f"meme-organizer-{self.profile.profile_id}.tar.gz")
        compat_json = self._write_release_metadata(manifest, resolved_tar, release_tag=release_tag)
        archived_path = self._archive_bundle(resolved_tar)
        (archived_path.parent / "compatibility.json").write_text(compat_json, encoding="utf-8")
        return archived_path

    def _write_release_metadata(
        self,
        manifest: PresetManifest,
        target_tar: Path,
        release_tag: str | None = None,
    ) -> str:
        """Записывает preset_manifest.json и README.md в директорию бандла, а compatibility.json возвращает для sidecar."""
        (self.bundle_dir / "preset_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        compat_spec = ReleaseCompatibility(
            schema_version=manifest.schema_version,
            release_tag=release_tag or self.profile.release_tag,
            profile_id=self.profile.profile_id,
            asset_name=self.profile.asset_name or target_tar.name,
            min_app_version=self.profile.min_app_version,
            min_app_version_code=self.profile.min_app_version_code,
            max_app_version=self.profile.max_app_version,
            max_app_version_code=self.profile.max_app_version_code,
        )
        compat_json = compat_spec.model_dump_json(indent=2) + "\n"
        logger.info("Генерация документации README.md...")
        (self.bundle_dir / "README.md").write_text(ReadmeGenerator.generate(manifest), encoding="utf-8")
        return compat_json

    def _normalize_onnx_ir(self) -> dict[str, str]:
        """Приводит ONNX к IR <= 9 для Android и возвращает хеши изменённых файлов."""
        import onnx

        updated_hashes: dict[str, str] = {}
        for onnx_file in self.bundle_dir.rglob("*.onnx"):
            proto = onnx.load(str(onnx_file), load_external_data=False)
            if proto.ir_version > 9:
                logger.warning(
                    "Модель %s имела ONNX IR version %d > 9. Снижаем до 9 для совместимости с ONNX Runtime...",
                    onnx_file.relative_to(self.bundle_dir),
                    proto.ir_version,
                )
                proto.ir_version = 9
                onnx.save_model(proto, str(onnx_file), save_as_external_data=False)
                updated_hashes[onnx_file.relative_to(self.bundle_dir).as_posix()] = self._compute_sha256(onnx_file)
        return updated_hashes

    def _archive_bundle(self, output_tar: Path | None) -> Path:
        """Архивирует собранную директорию бандла в tar.gz."""
        if output_tar is None:
            output_tar = self.work_dir / f"meme-organizer-{self.profile.profile_id}.tar.gz"
        output_tar.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Архивация бандла в %s...", output_tar)
        with tarfile.open(output_tar, "w:gz") as tar:
            tar.add(self.bundle_dir, arcname=self.bundle_dir.name)
        size_mb = output_tar.stat().st_size / (1024 * 1024)
        logger.info("✅ Пакет поставки успешно собран: %s (размер: %.2f МБ)", output_tar, size_mb)
        return output_tar

    def _build_text_encoder_spec(self, onnx_model_path: Path) -> ComponentSpec:
        """Формирует спецификацию текстового энкодера для манифеста."""
        tok_path = self.bundle_dir / "tokenizer" / "tokenizer.json"
        aux = {"tokenizer/tokenizer.json": self._compute_sha256(tok_path)} if tok_path.exists() else {}
        return ComponentSpec(
            name="text_encoder",
            path="text_encoder_int8.onnx",
            sha256=self._compute_sha256(onnx_model_path),
            runtime="onnxruntime",
            inputs=[
                {"name": "input_ids", "dtype": "int64", "shape": ["batch", self.profile.max_length]},
                {"name": "attention_mask", "dtype": "int64", "shape": ["batch", self.profile.max_length]},
            ],
            outputs=[
                {"name": "sentence_embedding", "dtype": "float32", "shape": ["batch", self.profile.embedding_dim]},
            ],
            auxiliary_files=aux,
        )

    @staticmethod
    def _compute_sha256(file_path: Path) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _get_git_commit() -> str:
        git_bin = shutil.which("git")
        if not git_bin:
            return "unknown"
        try:
            out = subprocess.check_output(  # noqa: S603
                [git_bin, "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            return out.decode("utf-8").strip()
        except (subprocess.SubprocessError, OSError):
            return "unknown"

    @staticmethod
    def get_profile(profile_id: str) -> ModelBundleProfile:
        """Возвращает профиль сборки по идентификатору или выбрасывает KeyError."""
        if profile_id not in PROFILES:
            valid = ", ".join(PROFILES.keys())
            raise KeyError(f"Неизвестный профиль '{profile_id}'. Доступные: {valid}")
        return PROFILES[profile_id]
