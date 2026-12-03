"""Unit tests covering every schema record in the mobile delivery bundle."""

from __future__ import annotations

import io
import json
import tarfile
from typing import TYPE_CHECKING

import pytest

from meme_organizer.domain.preset_manifest import (
    AppCompatibility,
    BundleProvenance,
    ComponentSpec,
    HybridScoringConfig,
    PresetManifest,
    ReleaseCompatibility,
    TokenizerSpec,
)
from meme_organizer.export.bundle.release_publisher import GitHubReleasePublisher
from meme_organizer.export.generators.smoke_test_generator import (
    SmokeHybridRankingTest,
    SmokePairTest,
    SmokeSample,
    SmokeTestPack,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_app_compatibility_defaults_and_bounds() -> None:
    """Verify AppCompatibility defaults and optional upper-bound fields."""
    default_compat = AppCompatibility()
    assert default_compat.min_app_version == "0.1.0"
    assert default_compat.min_app_version_code == 1000
    assert default_compat.max_app_version is None
    assert default_compat.max_app_version_code is None

    bounded = AppCompatibility(
        min_app_version="3.0.0",
        min_app_version_code=3000000,
        max_app_version="3.9.9",
        max_app_version_code=3009009,
    )
    assert bounded.min_app_version == "3.0.0"
    assert bounded.min_app_version_code == 3000000
    assert bounded.max_app_version == "3.9.9"
    assert bounded.max_app_version_code == 3009009


def test_release_compatibility_round_trip() -> None:
    """Verify ReleaseCompatibility serializes and validates all release fields."""
    compat = ReleaseCompatibility(
        schema_version="0.1.0",
        release_tag="v3.1.0-mobile",
        profile_id="mobile-v3.1.0",
        asset_name="meme-organizer-mobile-v3.1.0.tar.gz",
        min_app_version="3.0.0",
        min_app_version_code=3000000,
        max_app_version=None,
        max_app_version_code=None,
    )
    payload = json.loads(compat.model_dump_json())
    assert payload["release_tag"] == "v3.1.0-mobile"
    assert payload["profile_id"] == "mobile-v3.1.0"
    assert payload["asset_name"] == "meme-organizer-mobile-v3.1.0.tar.gz"
    assert payload["min_app_version_code"] == 3000000

    restored = ReleaseCompatibility.model_validate(payload)
    assert restored == compat


def test_preset_manifest_excludes_compatibility_and_release_tag() -> None:
    """Verify PresetManifest holds model/pipeline metadata without duplicating compatibility."""
    manifest = PresetManifest(
        model_name="cointegrated/rubert-tiny2",
        embedding_dimension=312,
        max_sequence_length=64,
        tokenizer=TokenizerSpec(
            recommended_asset="tokenizer/tokenizer.json",
            max_length=64,
            special_token_ids={"cls": 2, "sep": 3, "pad": 0, "unk": 1},
        ),
        hybrid_scoring=HybridScoringConfig(
            dense_weight=0.55,
            bm25_weight=0.45,
            formula="0.55 * minmax(cosine_similarity) + 0.45 * minmax(bm25_score)",
        ),
        provenance=BundleProvenance(
            git_commit="abc1234",
            dataset_path="data/gold.json",
            splits_path="data/splits.json",
            onnx_sha256="a" * 64,
            pytorch_onnx_mean_cosine_similarity=0.999,
            pytorch_onnx_max_abs_diff=0.001,
            evaluated_onnx_test_metrics={"mrr@5": 0.75},
        ),
        components=[
            ComponentSpec(
                name="text_encoder",
                path="text_encoder_int8.onnx",
                sha256="b" * 64,
                runtime="onnxruntime",
                inputs=[{"name": "input_ids", "dtype": "int64"}],
                outputs=[{"name": "sentence_embedding", "dtype": "float32"}],
            )
        ],
    )
    dumped = manifest.model_dump()
    assert "compatibility" not in dumped
    assert "release_tag" not in dumped
    assert manifest.schema_version == "0.1.0"
    assert manifest.components[0].name == "text_encoder"
    assert manifest.provenance is not None
    assert manifest.provenance.evaluated_onnx_test_metrics["mrr@5"] == 0.75


def test_smoke_test_pack_schema_all_sections() -> None:
    """Verify SmokeTestPack validates samples, similarity, and hybrid ranking records."""
    pack = SmokeTestPack(
        model_name="cointegrated/rubert-tiny2",
        embedding_dimension=312,
        samples=[
            SmokeSample(
                sample_id="q1",
                text_type="query",
                raw_text="привет",
                formatted_text="query: привет",
                bm25_tokens=["привет"],
                input_ids=[2, 100, 3],
                attention_mask=[1, 1, 1],
                embedding_dim=2,
                l2_norm=1.0,
                embedding_head=[0.6, 0.8],
                full_embedding=[0.6, 0.8],
            )
        ],
        similarity_tests=[
            SmokePairTest(
                query_id="q1",
                passage_id="p1",
                query_text="привет",
                passage_text="здравствуйте",
                expected_cosine_similarity=0.9,
            )
        ],
        hybrid_ranking_tests=[
            SmokeHybridRankingTest(
                query_id="q1",
                query_text="привет",
                dense_weight=0.55,
                bm25_weight=0.45,
                passage_ids=["p1", "p2"],
                dense_raw_scores=[0.9, 0.1],
                dense_norm_scores=[1.0, 0.0],
                bm25_raw_scores=[2.0, 0.0],
                bm25_norm_scores=[1.0, 0.0],
                hybrid_scores=[1.0, 0.0],
                expected_ranking=["p1", "p2"],
            )
        ],
    )
    restored = SmokeTestPack.model_validate_json(pack.model_dump_json())
    assert len(restored.samples) == 1
    assert restored.similarity_tests[0].expected_cosine_similarity == 0.9
    assert restored.hybrid_ranking_tests[0].expected_ranking == ["p1", "p2"]


def test_write_compatibility_json_extracts_from_archive(tmp_path: Path) -> None:
    """Verify GitHubReleasePublisher.write_compatibility_json extracts compatibility.json from tar.gz."""
    compat = ReleaseCompatibility(
        release_tag="v3.1.0-mobile",
        profile_id="mobile-v3.1.0",
        asset_name="meme-organizer-mobile-v3.1.0.tar.gz",
        min_app_version="3.0.0",
        min_app_version_code=3000000,
    )
    archive_path = tmp_path / "meme-organizer-mobile-v3.1.0.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        raw = compat.model_dump_json(indent=2).encode("utf-8")
        info = tarfile.TarInfo(name="meme-organizer-mobile-v3.1.0/compatibility.json")
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))

    out_path = GitHubReleasePublisher.write_compatibility_json(archive_path, output_path=tmp_path / "out.json")
    loaded = ReleaseCompatibility.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert loaded == compat


def test_write_compatibility_json_raises_when_missing(tmp_path: Path) -> None:
    """Verify GitHubReleasePublisher.write_compatibility_json fails if compatibility.json is absent."""
    archive_path = tmp_path / "empty.tar.gz"
    with tarfile.open(archive_path, "w:gz"):
        pass

    with pytest.raises(FileNotFoundError, match="compatibility.json"):
        GitHubReleasePublisher.write_compatibility_json(archive_path)
