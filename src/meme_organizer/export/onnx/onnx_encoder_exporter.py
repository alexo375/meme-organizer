"""ONNX FP32 export and INT8 dynamic quantization for frozen visual and audio encoders."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModel

from meme_organizer.export.onnx.onnx_quantizer import OnnxQuantizer


class _DinoV2Wrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self._model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self._model(pixel_values=pixel_values)
        cls = out.last_hidden_state[:, 0, :]
        return torch.nn.functional.normalize(cls, p=2, dim=-1)


class _AstWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self._model = model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        out = self._model(input_values=input_values)
        pooled = out.last_hidden_state.mean(dim=1)
        return torch.nn.functional.normalize(pooled, p=2, dim=-1)


class OnnxEncoderExporter:
    """Exports DINOv2-small and AST-AudioSet to INT8 ONNX with parity verification."""

    def __init__(self, output_dir: Path = Path("models/clustering")) -> None:
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def export_dinov2(self, model_name: str = "facebook/dinov2-small") -> dict[str, Any]:
        """Export DINOv2-small to visual_encoder.int8.onnx and verify parity."""
        base = AutoModel.from_pretrained(model_name)
        base.eval()
        wrapper = _DinoV2Wrapper(base)
        dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)

        fp32_path = self._output_dir / "visual_encoder.fp32.onnx"
        int8_path = self._output_dir / "visual_encoder.int8.onnx"
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(fp32_path),
            input_names=["pixel_values"],
            output_names=["embedding"],
            dynamic_axes={"pixel_values": {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=17,
        )
        OnnxQuantizer.quantize_dynamic_int8(fp32_path, int8_path)
        fp32_path.unlink(missing_ok=True)

        with torch.no_grad():
            pt_vec = wrapper(dummy).numpy()[0]
        return self._benchmark_onnx(int8_path, {"pixel_values": dummy.numpy()}, pt_vec)

    def export_ast(self, model_name: str = "MIT/ast-finetuned-audioset-10-10-0.4593") -> dict[str, Any]:
        """Export AST-AudioSet to audio_encoder.int8.onnx and verify parity."""
        base = AutoModel.from_pretrained(model_name)
        base.eval()
        wrapper = _AstWrapper(base)
        dummy = torch.randn(1, 1024, 128, dtype=torch.float32)

        fp32_path = self._output_dir / "audio_encoder.fp32.onnx"
        int8_path = self._output_dir / "audio_encoder.int8.onnx"
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(fp32_path),
            input_names=["input_values"],
            output_names=["embedding"],
            dynamic_axes={"input_values": {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=17,
        )
        OnnxQuantizer.quantize_dynamic_int8(fp32_path, int8_path)
        fp32_path.unlink(missing_ok=True)

        with torch.no_grad():
            pt_vec = wrapper(dummy).numpy()[0]
        return self._benchmark_onnx(int8_path, {"input_values": dummy.numpy()}, pt_vec)

    def _benchmark_onnx(
        self,
        onnx_path: Path,
        feed: dict[str, np.ndarray],
        pt_vec: np.ndarray,
    ) -> dict[str, Any]:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        t0 = time.perf_counter()
        ort_vec = np.asarray(sess.run(None, feed)[0][0], dtype=np.float32)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        cos_sim = float(np.dot(pt_vec, ort_vec))
        size_mb = onnx_path.stat().st_size / (1024 * 1024)
        return {
            "path": str(onnx_path),
            "size_mb": round(size_mb, 2),
            "latency_ms": round(latency_ms, 2),
            "cosine_parity": round(cos_sim, 5),
        }
