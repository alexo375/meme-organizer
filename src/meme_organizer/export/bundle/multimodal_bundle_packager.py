"""Упаковка мультимодальных компонентов (OCR, ASR, Fusion) и эталонных smoke-тестов."""

import hashlib
import json
import shutil
from pathlib import Path

import mlflow
import numpy as np
import onnxruntime
import rapidocr_onnxruntime
import torch
from huggingface_hub import hf_hub_download

from meme_organizer.config import AppConfig, MlflowConfig
from meme_organizer.domain.preset_manifest import ComponentSpec
from meme_organizer.export.bundle.bundle_profiles import ModelBundleProfile
from meme_organizer.export.generators.multimodal_smoke_generator import MultimodalSmokeGenerator
from meme_organizer.retrieval.fusion.gated_attention_fusion import GatedAttentionFusion


class MultimodalBundlePackager:
    """Упаковщик мультимодальных ONNX-компонентов и smoke-тестов бандла."""

    def __init__(self, bundle_dir: Path, profile: ModelBundleProfile) -> None:
        self.bundle_dir = bundle_dir
        self.profile = profile

    def bundle_assets(self, config: AppConfig) -> list[ComponentSpec]:
        """Упаковывает OCR, ASR и GatedAttentionFusion ONNX в мультимодальный бандл."""
        specs: list[ComponentSpec] = []
        specs.extend(self._bundle_ocr())
        specs.append(self._bundle_asr())
        fusion_spec = self._bundle_fusion(config)
        if fusion_spec is not None:
            specs.append(fusion_spec)
        specs.extend(self._bundle_clustering())
        return specs

    def _bundle_clustering(self) -> list[ComponentSpec]:
        specs: list[ComponentSpec] = []
        domains = self.profile.extra_metadata.get("domains", {})
        if not isinstance(domains, dict):
            return specs
        src_dir = Path("models/clustering")
        dst_dir = self.bundle_dir / "clustering"
        for key, fname in (("visual", "visual_encoder.int8.onnx"), ("audio", "audio_encoder.int8.onnx")):
            if key not in domains:
                continue
            src = src_dir / fname
            if not src.is_file():
                continue
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / fname
            shutil.copy2(src, dst)
            specs.append(
                ComponentSpec(
                    name=f"{key}_encoder",
                    path=f"clustering/{fname}",
                    runtime="onnx",
                    sha256=self._compute_sha256(dst),
                )
            )
        return specs

    def _bundle_ocr(self) -> list[ComponentSpec]:
        specs: list[ComponentSpec] = []
        ocr_dst = self.bundle_dir / "ocr"
        ocr_dst.mkdir(parents=True, exist_ok=True)
        ocr_src = Path("models/ocr/cyrillic_ppocrv5")
        for fname in ("inference.onnx", "dict.txt"):
            if (ocr_src / fname).exists():
                shutil.copy2(ocr_src / fname, ocr_dst / fname)

        yolo_path = Path("models/ocr/detectors/yolo11n-text.int8.onnx")
        if not yolo_path.exists():
            yolo_path = Path("models/ocr/detectors/yolo11n-text.onnx")

        ocr_meta = str(self.profile.extra_metadata.get("domains", {}).get("ocr", ""))
        is_yolo = "yolo" in self.profile.profile_id or "yolo" in ocr_meta or "v5" in self.profile.profile_id
        if is_yolo and yolo_path.exists():
            shutil.copy2(yolo_path, ocr_dst / "det.onnx")
            specs.append(
                ComponentSpec(
                    name="ocr_det",
                    path="ocr/det.onnx",
                    sha256=self._compute_sha256(ocr_dst / "det.onnx"),
                    runtime="onnxruntime",
                    inputs=[{"name": "images", "dtype": "float32", "shape": [1, 3, 640, 640]}],
                    outputs=[{"name": "output0", "dtype": "float32", "shape": [1, 5, 8400]}],
                    preprocessing={
                        "architecture": "yolo11n-text",
                        "color": "RGB",
                        "scale": 1.0 / 255.0,
                        "mean": [0.0, 0.0, 0.0],
                        "std": [1.0, 1.0, 1.0],
                        "input_size": 640,
                        "conf_thresh": 0.40,
                        "nms_thresh": 0.45,
                        "zero_opencv": True,
                        "line_clustering": {
                            "enabled": True,
                            "vertical_overlap_ratio": 0.50,
                            "max_horizontal_gap_ratio": 1.80,
                        },
                        "track_accumulation": {
                            "time_window_s": 1.5,
                            "fuzzy_threshold": 0.82,
                            "jitter_tie_breaker": "higher_confidence",
                        },
                    },
                )
            )
        else:
            det_candidates = list(Path(rapidocr_onnxruntime.__file__).parent.rglob("*det*.onnx"))
            if det_candidates:
                shutil.copy2(det_candidates[0], ocr_dst / "det.onnx")
                specs.append(
                    ComponentSpec(
                        name="ocr_det",
                        path="ocr/det.onnx",
                        sha256=self._compute_sha256(ocr_dst / "det.onnx"),
                        runtime="onnxruntime",
                        inputs=[{"name": "x", "dtype": "float32", "shape": [1, 3, "h", "w"]}],
                        outputs=[{"name": "sigmoid_0.tmp_0", "dtype": "float32", "shape": [1, 1, "h", "w"]}],
                        preprocessing={
                            "color": "BGR",
                            "scale": 1.0 / 255.0,
                            "mean": [0.485, 0.456, 0.406],
                            "std": [0.229, 0.224, 0.225],
                            "resize_multiple": 32,
                            "thresh": 0.3,
                            "box_thresh": 0.5,
                            "unclip_ratio": 1.6,
                            "max_candidates": 1000,
                        },
                    )
                )
        if (ocr_dst / "inference.onnx").exists():
            dict_path = ocr_dst / "dict.txt"
            ocr_aux = {"ocr/dict.txt": self._compute_sha256(dict_path)} if dict_path.exists() else {}
            specs.append(
                ComponentSpec(
                    name="ocr_rec",
                    path="ocr/inference.onnx",
                    sha256=self._compute_sha256(ocr_dst / "inference.onnx"),
                    runtime="onnxruntime",
                    inputs=[{"name": "x", "dtype": "float32", "shape": ["batch", 3, 48, "w"]}],
                    outputs=[{"name": "softmax_2.tmp_0", "dtype": "float32", "shape": ["batch", "seq", "vocab"]}],
                    preprocessing={
                        "height": 48,
                        "padding_value": 0,
                        "mean": [0.5, 0.5, 0.5],
                        "std": [0.5, 0.5, 0.5],
                        "decoding": "ctc_greedy",
                    },
                    auxiliary_files=ocr_aux,
                )
            )
        return specs

    def _bundle_asr(self) -> ComponentSpec:
        asr_dst = self.bundle_dir / "asr"
        asr_dst.mkdir(parents=True, exist_ok=True)
        asr_repo = "Smirnov75/GigaAM-v3-sherpa-onnx"
        for src_name, dst_name in {
            "gigaam_v3_e2e_ctc_int8.onnx": "model.int8.onnx",
            "gigaam_v3_e2e_ctc_tokens.txt": "tokens.txt",
        }.items():
            src_file = hf_hub_download(repo_id=asr_repo, filename=src_name, revision="main")  # nosec B615
            shutil.copy2(src_file, asr_dst / dst_name)
        tok_asr_path = asr_dst / "tokens.txt"
        asr_aux = {"asr/tokens.txt": self._compute_sha256(tok_asr_path)} if tok_asr_path.exists() else {}
        return ComponentSpec(
            name="asr",
            path="asr/model.int8.onnx",
            sha256=self._compute_sha256(asr_dst / "model.int8.onnx"),
            runtime="onnx-nemo-ctc",
            inputs=[{"name": "audio_signal", "dtype": "float32", "shape": ["batch", 80, "frames"]}],
            outputs=[{"name": "logprobs", "dtype": "float32", "shape": ["batch", "t", "vocab"]}],
            preprocessing={
                "sample_rate": 16000,
                "pcm": "mono_float32",
                "features": "80d_log_mel_fbank",
                "chunk_seconds": 25,
            },
            auxiliary_files=asr_aux,
        )

    def _bundle_fusion(self, config: AppConfig) -> ComponentSpec | None:
        client = mlflow.MlflowClient(tracking_uri=config.mlflow_tracking_uri)
        exp = client.get_experiment_by_name(MlflowConfig.experiment_fusion)
        if exp is None:
            return None
        runs = client.search_runs(
            [exp.experiment_id],
            filter_string="tags.mlflow.runName = 'fusion_gated_attention_4ch' and attributes.status = 'FINISHED'",
            max_results=1,
        )
        if not runs:
            return None
        pt_path = mlflow.artifacts.download_artifacts(
            run_id=runs[0].info.run_id,
            artifact_path="model/gated_attention_fusion.pt",
            tracking_uri=config.mlflow_tracking_uri,
        )
        gate = GatedAttentionFusion(query_dim=self.profile.embedding_dim, num_channels=4, hidden_dim=64)
        gate.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
        fusion_path = self.bundle_dir / "gated_attention_fusion.onnx"
        gate.export_onnx(str(fusion_path), query_dim=self.profile.embedding_dim, num_channels=4)
        return ComponentSpec(
            name="fusion",
            path="gated_attention_fusion.onnx",
            sha256=self._compute_sha256(fusion_path),
            runtime="onnxruntime",
            inputs=[
                {"name": "query_emb", "dtype": "float32", "shape": ["n_queries", self.profile.embedding_dim]},
                {"name": "channel_scores", "dtype": "float32", "shape": ["n_queries", "n_docs", 4]},
                {"name": "channel_mask", "dtype": "bool", "shape": ["n_docs", 4]},
            ],
            outputs=[{"name": "fused_scores", "dtype": "float32", "shape": ["n_queries", "n_docs"]}],
        )

    def append_smoke_tests(self) -> None:
        """Добавляет эталонные тесты для fusion, OCR и ASR в smoke_test_pack.json."""
        smoke_path = self.bundle_dir / "smoke_test_pack.json"
        if not smoke_path.exists():
            return
        pack = json.loads(smoke_path.read_text(encoding="utf-8"))

        fusion_path = self.bundle_dir / "gated_attention_fusion.onnx"
        if fusion_path.exists():
            rng = np.random.default_rng(42)
            q_emb = rng.standard_normal((1, self.profile.embedding_dim), dtype=np.float32)
            c_scores = np.array([[[0.9, 0.8, 0.7, 0.0], [0.2, 0.3, 0.0, 0.6]]], dtype=np.float32)
            c_mask = np.array([[True, True, True, False], [True, True, False, True]], dtype=bool)
            sess = onnxruntime.InferenceSession(str(fusion_path), providers=["CPUExecutionProvider"])
            fused = sess.run(None, {"query_emb": q_emb, "channel_scores": c_scores, "channel_mask": c_mask})[0]
            pack["fusion_tests"] = [
                {
                    "query_emb": [round(float(x), 6) for x in q_emb[0]],
                    "channel_scores": c_scores.tolist(),
                    "channel_mask": c_mask.tolist(),
                    "expected_fused_scores": [[round(float(x), 6) for x in fused[0]]],
                    "atol": 1e-4,
                }
            ]

        pack["ocr_tests"] = MultimodalSmokeGenerator.build_ocr_tests()
        pack["asr_tests"] = MultimodalSmokeGenerator.build_asr_tests()
        smoke_path.write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _compute_sha256(file_path: Path) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
