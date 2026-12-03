"""Генератор эталонных OCR и ASR smoke-тестов для мобильного бандла."""

import base64
import io
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from meme_organizer.extraction.ocr.chronological_track_accumulator import (
    ChronologicalTrackAccumulator,
    TimestampedText,
)


class MultimodalSmokeGenerator:
    """Генератор эталонных тестов для OCR и ASR компонентов бандла."""

    @staticmethod
    def build_ocr_tests() -> list[dict[str, object]]:
        """Формирует эталонные OCR-тесты (детекция, кластеризация строк, трекинг)."""
        ref_img_path = Path(__file__).resolve().parent.parent.parent / "resources" / "ocr_smoke_reference.png"
        ocr_tests: list[dict[str, object]] = []
        if ref_img_path.exists():
            ocr_tests.append(
                {
                    "scope": "yolo_detector_and_rec_real_scene",
                    "image_base64_png": base64.b64encode(ref_img_path.read_bytes()).decode("ascii"),
                    "expected_text": "MEME TEST",
                    "expected_bounding_box": [141, 161, 407, 198],
                    "tolerance_pixels": 8,
                }
            )
        else:
            img = Image.new("RGB", (200, 60), color=(255, 255, 255))
            ImageDraw.Draw(img).text((20, 20), "MEME", fill=(0, 0, 0))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            ocr_tests.append(
                {
                    "scope": "end_to_end_text",
                    "image_base64_png": base64.b64encode(buf.getvalue()).decode("ascii"),
                    "expected_text": "MEME",
                }
            )

        ocr_tests.append(
            {
                "scope": "spatial_line_clustering_merge",
                "input_word_boxes": [
                    {"x1": 10.0, "y1": 50.0, "x2": 60.0, "y2": 80.0, "score": 0.95},
                    {"x1": 70.0, "y1": 52.0, "x2": 130.0, "y2": 81.0, "score": 0.94},
                    {"x1": 140.0, "y1": 49.0, "x2": 210.0, "y2": 79.0, "score": 0.96},
                    {"x1": 10.0, "y1": 120.0, "x2": 150.0, "y2": 150.0, "score": 0.92},
                ],
                "expected_merged_lines": [
                    {"x1": 10.0, "y1": 49.0, "x2": 210.0, "y2": 81.0, "score": 0.96},
                    {"x1": 10.0, "y1": 120.0, "x2": 150.0, "y2": 150.0, "score": 0.92},
                ],
            }
        )
        acc_inputs = [
            TimestampedText(text="мы", t_start=0.0, t_end=0.3, confidence=0.90),
            TimestampedText(text="мы один человек", t_start=0.6, t_end=0.9, confidence=0.92),
            TimestampedText(text="привот мир", t_start=2.2, t_end=2.6, confidence=0.72),
            TimestampedText(text="привет мир", t_start=2.8, t_end=3.2, confidence=0.97),
            TimestampedText(text="вторая фраза", t_start=3.3, t_end=3.6, confidence=0.95),
            TimestampedText(text="привет мир", t_start=4.0, t_end=4.4, confidence=0.91),
        ]
        acc_expected = ChronologicalTrackAccumulator(time_window_s=1.5, fuzzy_threshold=0.82).assemble(acc_inputs)
        ocr_tests.append(
            {
                "scope": "chronological_track_accumulation",
                "time_window_s": 1.5,
                "fuzzy_threshold": 0.82,
                "input_events": [
                    {"text": ev.text, "t_start": ev.t_start, "t_end": ev.t_end, "confidence": ev.confidence}
                    for ev in acc_inputs
                ],
                "expected_lines": acc_expected,
            }
        )
        return ocr_tests

    @staticmethod
    def build_asr_tests() -> list[dict[str, object]]:
        """Формирует эталонные ASR-тесты (тишина и речевая фраза)."""
        wav_silence_buf = io.BytesIO()
        with wave.open(wav_silence_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(8000, dtype=np.int16).tobytes())
        asr_tests: list[dict[str, object]] = [
            {
                "case": "silence",
                "sample_rate": 16000,
                "wav_base64": base64.b64encode(wav_silence_buf.getvalue()).decode("ascii"),
                "expected_text": "",
                "expected_segments": [],
            }
        ]
        speech_wav_path = Path(__file__).resolve().parent.parent.parent / "resources" / "speech_sample_16k.wav"
        if speech_wav_path.exists():
            asr_tests.append(
                {
                    "case": "speech_phrase",
                    "sample_rate": 16000,
                    "wav_base64": base64.b64encode(speech_wav_path.read_bytes()).decode("ascii"),
                    "expected_text": "и сказке конец",
                    "expected_segments": ["и сказке конец"],
                }
            )
        return asr_tests
