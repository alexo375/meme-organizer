"""Tests for run_experiment.py --no-track and --no-cache flags."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from scripts import run_experiment

if TYPE_CHECKING:
    import pytest


class _StubAdapter:
    def prepare(self) -> None:
        pass

    def execute(self, tracker: Any = None) -> None:
        pass

    def compute_quality_metrics(self) -> dict[str, float]:
        return {"recall@5": 0.75}


class _StubSpec:
    def __init__(self, captured: dict[str, Any]) -> None:
        self.name = "stub"
        self.mlflow_experiment = "stub-exp"
        self._captured = captured

    def factory(self, _config: Any, params: dict[str, Any]) -> _StubAdapter:
        self._captured["params"] = params
        return _StubAdapter()


class _StubRegistry:
    def __init__(self, captured: dict[str, Any]) -> None:
        self._spec = _StubSpec(captured)

    def get(self, _domain: str) -> _StubSpec:
        return self._spec

    def parse_params(self, _raw: list[str]) -> dict[str, Any]:
        return {}


def test_no_track_and_no_cache_flags(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(run_experiment.ExperimentRegistry, "create_default", lambda: _StubRegistry(captured))

    def _fail_tracker(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("ExperimentTracker must not be called with --no-track")

    monkeypatch.setattr(run_experiment, "ExperimentTracker", _fail_tracker)

    exit_code = run_experiment.main(["--domain", "stub", "--no-track", "--no-cache"])
    assert exit_code == 0
    assert captured["params"]["use_cache"] is False
    out = json.loads(capsys.readouterr().out)
    assert out["metrics"]["recall@5"] == 0.75
