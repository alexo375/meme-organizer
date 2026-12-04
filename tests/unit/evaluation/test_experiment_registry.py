"""Unit tests for ExperimentRegistry and typed CLI parameter parsing."""

import pytest

from meme_organizer.evaluation.pipeline.experiment_registry import ExperimentRegistry


def test_default_registry_contains_all_domains() -> None:
    """Verify default registry registers text, ocr, asr, and fusion."""
    registry = ExperimentRegistry.create_default()
    names = [spec.name for spec in registry.list_experiments()]
    assert names == ["asr", "clustering", "fusion", "ocr", "similar", "text"]


def test_registry_unknown_domain_raises_key_error() -> None:
    """Verify unknown domain raises KeyError with available domains."""
    registry = ExperimentRegistry.create_default()
    with pytest.raises(KeyError, match="Unknown experiment domain"):
        registry.get("nonexistent")


def test_parse_params_coerces_types() -> None:
    """Verify key=value strings are coerced to bool, int, float, and str."""
    parsed = ExperimentRegistry.parse_params(
        [
            "alpha=0.35",
            "epochs=10",
            "use_vad=true",
            "strict=FALSE",
            "mode=hybrid",
        ]
    )
    assert parsed == {
        "alpha": 0.35,
        "epochs": 10,
        "use_vad": True,
        "strict": False,
        "mode": "hybrid",
    }
    assert isinstance(parsed["alpha"], float)
    assert isinstance(parsed["epochs"], int)
    assert isinstance(parsed["use_vad"], bool)


def test_parse_params_invalid_format_raises() -> None:
    """Verify missing '=' in parameter raises ValueError."""
    with pytest.raises(ValueError, match="expected key=value"):
        ExperimentRegistry.parse_params(["invalid_param"])
