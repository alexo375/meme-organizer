# Текстовый поиск

## Что проверялось

Проверялись лексический поиск BM25, zero-shot мультиязычные плотные энкодеры, LoRA-дообучение `intfloat/multilingual-e5-small` и переранжирование кросс-энкодером. От кросс-энкодера отказались, так как он не укладывался в бюджет задержки на мобильном CPU и не давал достаточного прироста поверх позднего слияния.

## Что утверждено для v0.1.0-mobile

Пайплайн объединяет BM25 и дообученный с LoRA `intfloat/multilingual-e5-small` в динамическом INT8 ONNX (`text_encoder_int8.onnx`). Размерность эмбеддингов равна 384, `max_length = 64`, префиксы `query: ` и `passage: `, веса `dense_weight = 0.30` и `bm25_weight = 0.64`. Реализация находится в `src/meme_organizer/retrieval/text/` и `src/meme_organizer/retrieval/fusion/hybrid_retriever.py`.
