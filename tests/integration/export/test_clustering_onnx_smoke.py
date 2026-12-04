"""Smoke tests for exported visual and audio INT8 ONNX encoders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

VISUAL_ONNX = Path("models/clustering/visual_encoder.int8.onnx")
AUDIO_ONNX = Path("models/clustering/audio_encoder.int8.onnx")


@pytest.mark.skipif(not VISUAL_ONNX.is_file(), reason="visual_encoder.int8.onnx not exported")
def test_visual_encoder_onnx_smoke() -> None:
    sess = ort.InferenceSession(str(VISUAL_ONNX), providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
    out = np.asarray(sess.run(None, {"pixel_values": dummy})[0], dtype=np.float32)
    assert out.shape == (1, 384)
    assert np.isclose(np.linalg.norm(out[0]), 1.0, atol=1e-3)


@pytest.mark.skipif(not AUDIO_ONNX.is_file(), reason="audio_encoder.int8.onnx not exported")
def test_audio_encoder_onnx_smoke() -> None:
    sess = ort.InferenceSession(str(AUDIO_ONNX), providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 1024, 128), dtype=np.float32)
    out = np.asarray(sess.run(None, {"input_values": dummy})[0], dtype=np.float32)
    assert out.shape == (1, 768)
    assert np.isclose(np.linalg.norm(out[0]), 1.0, atol=1e-3)
