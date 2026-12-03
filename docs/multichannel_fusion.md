# Многоканальное слияние

## Что проверялось

Проверялись линейная взвешенная сумма, RRF и обучаемый gate-механизм `GatedAttentionFusion` поверх четырех каналов: BM25, метаданных, OCR и ASR.

## Что утверждено для v0.1.0-mobile

Используется `GatedAttentionFusion`, экспортированный в `gated_attention_fusion.onnx` (`hidden_dim = 64`, 4 канала, булева маска каналов). Реализация находится в `src/meme_organizer/retrieval/fusion/gated_attention_fusion.py`.
