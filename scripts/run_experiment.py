#!/usr/bin/env python3
"""Универсальный CLI-запуск экспериментов по доменам с трекингом в MLflow."""

from __future__ import annotations

import argparse
import json
import sys

import mlflow

from meme_organizer.config import AppConfig
from meme_organizer.evaluation.metrics.experiment_tracker import ExperimentTracker
from meme_organizer.evaluation.pipeline.experiment_registry import ExperimentRegistry


def build_parser() -> argparse.ArgumentParser:
    """Создает парсер аргументов CLI."""
    parser = argparse.ArgumentParser(description="Run Meme Organizer ML experiments with MLflow tracking.")
    parser.add_argument("--list", action="store_true", help="List available experiment domains and exit.")
    parser.add_argument("--domain", type=str, help="Experiment domain (e.g., text, ocr, asr, fusion).")
    parser.add_argument("--run-name", type=str, default=None, help="Optional MLflow run name.")
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Typed adapter parameter override (repeatable).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate adapter instantiation without running.")
    parser.add_argument("--no-track", action="store_true", help="Run without MLflow tracking.")
    parser.add_argument("--no-cache", action="store_true", help="Bypass EmbeddingStore SQLite cache.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    args = build_parser().parse_args(argv)
    registry = ExperimentRegistry.create_default()

    if args.list:
        for spec in registry.list_experiments():
            print(f"{spec.name:10s} | {spec.mlflow_experiment:25s} | {spec.description}")
        return 0

    if not args.domain:
        print("Error: --domain is required unless --list is specified.", file=sys.stderr)
        return 2

    spec = registry.get(args.domain)
    params = registry.parse_params(args.param)
    if args.no_cache:
        params["use_cache"] = False
    config = AppConfig()
    adapter = spec.factory(config, params)

    if args.dry_run:
        print(json.dumps({"status": "dry_run_ok", "domain": spec.name, "params": params}, ensure_ascii=False))
        return 0

    if args.no_track:
        adapter.prepare()
        adapter.execute()
        metrics = adapter.compute_quality_metrics()
    else:
        tracker = ExperimentTracker(tracking_uri=config.mlflow_tracking_uri, experiment_name=spec.mlflow_experiment)
        with tracker.start_run(run_name=args.run_name or spec.name):
            adapter.prepare()
            adapter.execute(tracker=tracker)
            metrics = adapter.compute_quality_metrics()
            mlflow.log_params(adapter.get_params())
            mlflow.log_metrics(metrics)

    print(json.dumps({"domain": spec.name, "metrics": metrics}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
