# Meme Organizer ML

Пайплайн поиска и извлечения признаков для мобильного приложения Meme Organizer под ONNX Runtime Mobile с квантизацией INT8.

## Установка

```bash
uv sync
```

## Основные команды

Список и запуск экспериментов с логированием в MLflow:

```bash
uv run python scripts/run_experiment.py --list
uv run python scripts/run_experiment.py --domain text --dry-run
```

Статические проверки и юнит-тесты перед коммитом:

```bash
just check-fast
```

Сборка мобильного бандла:

```bash
uv run python scripts/build_mobile_bundle.py --profile <profile_id>
```

## Документация

- [Текстовый поиск](docs/text_retrieval.md): лексический и плотный поиск.
- [OCR-пайплайн](docs/ocr_pipeline.md): детекция, распознавание и трекинг текста на изображениях, gif и видео.
- [ASR-пайплайн](docs/asr_pipeline.md): распознавание речи из аудиодорожек.
- [Многоканальное слияние](docs/multichannel_fusion.md): объединение сигналов поиска.
- [Мобильный бандл](docs/mobile_bundle.md): упаковка моделей, манифест совместимости и smoke-проверки.
- [История проекта](docs/history.md): ключевые этапы развития архитектуры.
