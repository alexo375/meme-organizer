# OCR-пайплайн

## Что проверялось

Проверялись Tesseract, PP-OCR DBNet, `PP-OCRv6-Tiny`, `SVTRv2` и связка `YOLO11n-Text` с `PP-OCRv5-Mobile`. Tesseract плохо справлялся со стилизованными шрифтами мемов и кириллицей. `SVTRv2` оказался в 5–10 раз медленнее на CPU без прироста точности, а `PP-OCRv6-Tiny` пропускал одиночную пунктуацию.

## Что утверждено для v0.1.0-mobile

Используется детектор `yolo11n-text.int8.onnx` без зависимости от OpenCV, 2D-группировка слов в строки `SpatialLineClusterer` (`vertical_overlap_ratio = 0.50`, `max_horizontal_gap_ratio = 1.80`), распознаватель `cyrillic_PP-OCRv5_mobile_rec_onnx` и трекер `ChronologicalTrackAccumulator` с закрытием треков через `t_start + 1.5s`, порогом `fuzzy_threshold = 0.82` и выбором более уверенного чтения при джиттере. Реализация находится в `src/meme_organizer/extraction/ocr/`.
