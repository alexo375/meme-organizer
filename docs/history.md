# История проекта

## Разметка датасета и бейзлайны

Проект начинался с пайплайна разметки bronze-to-silver и подготовки сплитов без утечек (`splits_v1.json`). Первые эксперименты по текстовому поиску сравнили BM25, zero-shot энкодеры и LoRA-дообучение `intfloat/multilingual-e5-small`. В итоге выбрали гибрид BM25 и INT8 `multilingual-e5-small`, а от кросс-энкодера отказались из-за задержки на CPU.

## Мультимодальное извлечение (OCR и ASR)

Для индексации изображений и видео добавили OCR, ASR и четырехканальное слияние (`GatedAttentionFusion`). OCR начинался с PP-OCR DBNet и Tesseract, затем перешел на `YOLO11n-Text` без OpenCV, `SpatialLineClusterer` для склейки строк, `PP-OCRv5-Mobile` для кириллицы и спецсимволов и `ChronologicalTrackAccumulator` для видео. ASR начинался с `Whisper-tiny` INT8 и был заменен на `GigaAM-v3 E2E CTC` INT8 с ускорением P50 в 3.8 раза и снижением пустых расшифровок в 4 раза.

## Релизный бейзлайн и очистка инструментов

Версионирование сбросили к `v0.1.0-mobile` (`mobile-v0.1.0`) с отдельным `compatibility.json` (`min_app_version = "0.1.0"`, `min_app_version_code = 1000`) и строгой проверкой `SmokePackVerifier`. Легаси-экстракторы, кросс-энкодер и Jupyter-ноутбуки удалили, заменив их реестром `ExperimentRegistry` и CLI-скриптом `scripts/run_experiment.py`.
