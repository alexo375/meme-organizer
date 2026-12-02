# Meme Organizer Mobile ML Engine (ONNX)

Пакет для локального поиска мемов и видеореакций в Android-приложении. Поддерживает профили поставки:
- `v1.x.x-mobile` (`multilingual-e5-small-finetuned`): текстовый поиск (Dense + BM25).
- `v2.0.x-mobile` (`multimodal-v3`): 4-канальный мультимодальный поиск (BM25 + Meta + PP-OCR DBNet + GigaAM-CTC ASR) с `gated_attention_fusion.onnx`.
- `v2.1.x-mobile` (`multimodal-v4`): 4-канальный мультимодальный поиск с YOLO11n-Text OCR (Zero-OpenCV) + GigaAM-CTC ASR + `gated_attention_fusion.onnx`.
- `v3.0.x-mobile` (`multimodal-v5`): обновленный OCR-пайплайн с обязательной 2D-склейкой строк (`SpatialLineClusterer`), распознаванием через `PP-OCRv5-Mobile` (поддержка кириллицы, латиницы и спецсимволов) и хронологическим трекером (`ChronologicalTrackAccumulator`).

## 1. Состав пакета

### Базовые компоненты
Все ONNX-модели в бандле экспортированы с ONNX IR версии <= 9 и стандартным набором операторов для широкой совместимости. Выбор конкретных Android-библиотек для запуска ONNX, токенизации и аудио-препроцессинга (а также их версий) остается на стороне мобильного клиента; контракт задается форматом моделей, файлами токенизаторов и эталонными тестами из `smoke_test_pack.json`.

- `text_encoder_int8.onnx`: модель `$model_name` в формате ONNX (Dynamic INT8, IR <= 9).
  - Mean Pooling и L2-нормализация встроены в ONNX-граф.
  - Входы: `input_ids` `[batch, $max_sequence_length]` (`int64`), `attention_mask` `[batch, $max_sequence_length]` (`int64`).
  - Выход: `sentence_embedding` `[batch, $embedding_dimension]` (`float32`), L2-норма = `1.0`.
- `tokenizer/`: файлы токенизатора (`tokenizer.json`, `tokenizer_config.json`) в формате HuggingFace Tokenizers (специальные токены: `bos=$sp_bos`, `pad=$sp_pad`, `eos=$sp_eos`, `unk=$sp_unk`). Паритет токенизации и эмбеддингов проверяется по `smoke_test_pack.json`.
- `preset_manifest.json`: параметры модели, токенизации, формулы скоринга, требования к совместимости `compatibility` (`min_app_version`, `min_app_version_code`, `max_app_version`, `max_app_version_code`), список `components` с SHA-256 и метрики сборки (`schema_version: $schema_version`).
- `compatibility.json`: облегченный манифест совместимости (дублируется рядом с архивом в релизе GitHub), позволяющий клиенту проверить совместимость версии приложения (`min_app_version_code` / `max_app_version_code`) до скачивания основного архива `.tar.gz`.
- `smoke_test_pack.json`: эталонные входы и выходы для автопроверки паритета на устройстве (токенизация, эмбеддинги, гибридный ранжир, fusion, OCR детектор/склейка/трекер, ASR).

### Мультимодальные компоненты
- `ocr/`:
  - В `v2.0.x-mobile`: `det.onnx` (PP-OCR DBNet детектор: BGR, resize с кратным 32, mean/std нормализация).
  - В `v2.1.x-mobile` и `v3.0.x-mobile`: `det.onnx` (YOLO11n-Text детектор: RGB `[1, 3, 640, 640]`, нормализация `0.0..1.0`, zero-OpenCV).
  - `inference.onnx` (`cyrillic_PP-OCRv5_mobile_rec_onnx`): высота 48, padding, нормализация `[-1, 1]`, CTC greedy decoding по `dict.txt`.
- `asr/`: `GigaAM-CTC` (`model.int8.onnx` + `tokens.txt`), архитектура NeMo CTC: вход `audio_signal` ожидает 80-dim log-mel fbank из 16 kHz mono float32 PCM (`blank_id` = последний токен в `tokens.txt`), длинное аудио обрабатывается последовательными чанками по 20–25 с без перекрытия.
- `gated_attention_fusion.onnx`: Query-Conditioned Attention Gate (единый ONNX-файл, ~0.1 МБ).

---

## 2. Спецификация видео-индексации и частоты кадров (FPS)

При индексации видео/GIF в фоновом режиме (`WorkManager`):
- **Рекомендуемая частота выборки кадров:**
  - Для коротких мемов (до 5 секунд): равномерная выборка 3 ключевых кадров (`uniform_3`).
  - Для длинных видео: выборка **1–2 кадров в секунду** (оптимум скорость/качество; при динамичных субтитрах до 3 FPS).
- **Дедупликация:**
  - Перед запуском распознавания текста отбрасывайте визуальные дубликаты через IoU-трекинг боксов (`iou_threshold = 0.70`) и/или разностный хеш кропов (`dHash`).
- **Аудио-сегментация (GigaAM-CTC):**
  - Аудиодорожка извлекается в 16 kHz mono float32 PCM.
  - Разбивается на последовательные чанки по 20–25 секунд без перекрытия.
  - Каждый чанк транскрибируется в `asr_text` с сохранением таймкода начала.

---

## 3. Спецификация OCR: YOLO11n-Text + Line Clustering + PP-OCRv5 + Track Accumulator

В релизе `v3.0.0-mobile` детектор текста `yolo11n-text.int8.onnx` дополняется обязательным этапом объединения слов в строки (`SpatialLineClusterer`) перед подачей в `ocr/inference.onnx`, а итоговый поток строк собирается через `ChronologicalTrackAccumulator`.

### 3.1. Входной тензор детектора
- Имя входа: `images`
- Форма: `[1, 3, 640, 640]` (`float32`)
- Цветовая модель: **RGB**
- Нормализация: прямое деление на 255.0 в диапазон `[0.0, 1.0]` (без вычитания mean и std ImageNet).

### 3.2. Алгоритм Letterbox (сохранение пропорций)
Изображение масштабируется с сохранением аспектного соотношения и дополняется серым цветом `(114, 114, 114)` до `640x640`.

```kotlin
class LetterboxResult(
    val bitmap: Bitmap,
    val scale: Float,
    val padX: Float,
    val padY: Float
)

fun applyLetterbox(src: Bitmap, targetSize: Int = 640): LetterboxResult {
    val srcW = src.width.toFloat()
    val srcH = src.height.toFloat()
    val scale = minOf(targetSize / srcW, targetSize / srcH)
    val newW = (srcW * scale).roundToInt()
    val newH = (srcH * scale).roundToInt()
    val padX = (targetSize - newW) / 2f
    val padY = (targetSize - newH) / 2f

    val output = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(output)
    canvas.drawColor(Color.rgb(114, 114, 114))

    val scaledSrc = Bitmap.createScaledBitmap(src, newW, newH, true)
    canvas.drawBitmap(scaledSrc, padX, padY, null)
    return LetterboxResult(output, scale, padX, padY)
}
```

### 3.3. Декодирование выхода `output0` `[1, 5, 8400]`
- Выходной тензор `[1, 5, 8400]` транспонируется в 8400 строк вида:
  `[center_x, center_y, width, height, confidence]`.
- Фильтрация: отбрасываются все предсказания с `confidence < 0.40`.
- Восстановление координат в исходное изображение:
  ```kotlin
  val x1 = (cx - w / 2f - padX) / scale
  val y1 = (cy - h / 2f - padY) / scale
  val x2 = (cx + w / 2f - padX) / scale
  val y2 = (cy + h / 2f - padY) / scale
  ```

### 3.4. Non-Maximum Suppression (Zero-OpenCV NMS на Kotlin)
```kotlin
data class DetectedBox(
    val x1: Float, val y1: Float, val x2: Float, val y2: Float,
    val score: Float
) {
    val area: Float get() = maxOf(0f, x2 - x1) * maxOf(0f, y2 - y1)
}

fun calculateIoU(a: DetectedBox, b: DetectedBox): Float {
    val interX1 = maxOf(a.x1, b.x1)
    val interY1 = maxOf(a.y1, b.y1)
    val interX2 = minOf(a.x2, b.x2)
    val interY2 = minOf(a.y2, b.y2)
    val interArea = maxOf(0f, interX2 - interX1) * maxOf(0f, interY2 - interY1)
    val unionArea = a.area + b.area - interArea
    return if (unionArea > 0f) interArea / unionArea else 0f
}

fun runNms(boxes: List<DetectedBox>, iouThreshold: Float = 0.45f): List<DetectedBox> {
    val sorted = boxes.sortedByDescending { it.score }.toMutableList()
    val selected = mutableListOf<DetectedBox>()

    while (sorted.isNotEmpty()) {
        val current = sorted.removeAt(0)
        selected.add(current)
        sorted.removeAll { box -> calculateIoU(current, box) > iouThreshold }
    }
    return selected
}
```

### 3.5. Горизонтальное объединение слов в строки (`SpatialLineClusterer`)
В релизе `v3.0.0-mobile` перед вызовом распознавателя `ocr/inference.onnx` слова группируются в цельные строки (параметры по умолчанию строго соответствуют Python: `verticalOverlapRatio = 0.50f`, `maxHorizontalGapRatio = 1.80f`):
1. Боксы сортируются сверху вниз по вертикальному центру `yc = (y1 + y2) / 2`.
2. Бокс попадает в существующую строку, если `abs(yc - lineYc) < (1.0f - verticalOverlapRatio) * minOf(boxH, lineH)`. При добавлении вертикальные границы строки обновляются: `lineY1 = minOf(lineY1, box.y1)`, `lineY2 = maxOf(lineY2, box.y2)`.
3. Строки сортируются сверху вниз по центру `lineYc`.
4. Внутри каждой строки слова сортируются слева направо по `x1`. Два соседних бокса объединяются в одну фразу, если горизонтальный зазор `next.x1 - prev.x2 < maxHorizontalGapRatio * maxOf(prevH, nextH)`.

```kotlin
fun clusterAndMergeLines(
    boxes: List<DetectedBox>,
    verticalOverlapRatio: Float = 0.50f,
    maxHorizontalGapRatio: Float = 1.80f
): List<DetectedBox> {
    if (boxes.isEmpty()) return emptyList()

    data class LineCluster(var y1: Float, var y2: Float, val items: MutableList<DetectedBox>)

    val sorted = boxes.sortedBy { (it.y1 + it.y2) / 2f }
    val lines = mutableListOf<LineCluster>()

    for (box in sorted) {
        val h = maxOf(1f, box.y2 - box.y1)
        val yc = (box.y1 + box.y2) / 2f
        var placed = false

        for (line in lines) {
            val lineYc = (line.y1 + line.y2) / 2f
            val lineH = maxOf(1f, line.y2 - line.y1)
            val minH = minOf(h, lineH)

            if (kotlin.math.abs(yc - lineYc) < (1.0f - verticalOverlapRatio) * minH) {
                line.items.add(box)
                line.y1 = minOf(line.y1, box.y1)
                line.y2 = maxOf(line.y2, box.y2)
                placed = true
                break
            }
        }
        if (!placed) {
            lines.add(LineCluster(box.y1, box.y2, mutableListOf(box)))
        }
    }

    lines.sortBy { (it.y1 + it.y2) / 2f }

    val mergedBoxes = mutableListOf<DetectedBox>()
    for (line in lines) {
        val sortedWords = line.items.sortedBy { it.x1 }
        var cur = sortedWords[0]

        for (i in 1 until sortedWords.size) {
            val nextBox = sortedWords[i]
            val curH = maxOf(1f, cur.y2 - cur.y1)
            val nextH = maxOf(1f, nextBox.y2 - nextBox.y1)
            val gap = nextBox.x1 - cur.x2

            if (gap < maxHorizontalGapRatio * maxOf(curH, nextH)) {
                cur = DetectedBox(
                    x1 = minOf(cur.x1, nextBox.x1),
                    y1 = minOf(cur.y1, nextBox.y1),
                    x2 = maxOf(cur.x2, nextBox.x2),
                    y2 = maxOf(cur.y2, nextBox.y2),
                    score = maxOf(cur.score, nextBox.score)
                )
            } else {
                mergedBoxes.add(cur)
                cur = nextBox
            }
        }
        mergedBoxes.add(cur)
    }

    return mergedBoxes
}
```

### 3.6. Хронологический трекер субтитров (`ChronologicalTrackAccumulator`)
Распознанные строки отфильтровываются по порогу уверенности распознавателя (`recConfidence >= 0.50f`) и передаются в трекер в виде событий `(text, tStart, tEnd, confidence)`.

Правила жизненного цикла трека и выбора текста (проверяются тестом `chronological_track_accumulation` в `smoke_test_pack.json`):
1. **Порядок обработки:** события сортируются по времени первого появления `tStart` по возрастанию. Строки нормализуются (`lowercase`, `trim`, сжатие множественных пробелов в один). Пустые строки отбрасываются.
2. **Когда закрывается активный трек:** окно активности привязано к началу трека `tStart` и равно **`timeWindowS = 1.5` секунды** (пространственное смещение `Y` на этом этапе не проверяется, так как привязка боксов выполнена заранее). При поступлении нового события `ev` перебор открытых треков идет от самых свежих назад:
   - Пока `(ev.tStart - prev.tStart) <= 1.5` с, трек `prev` считается **активным** и проверяется на слияние.
   - Как только `(ev.tStart - prev.tStart) > 1.5` с, трек `prev` (и все более ранние) **закрывается** для дальнейшего слияния, цикл прерывается и для `ev` открывается новый трек.
3. **Какой вариант текста сохранять при слиянии (и при небольших различиях OCR):**
   - **Точное совпадение** (`normEv == normPrev`): сохраняется вариант с большей `confidence` (при равенстве — текущий `prev.text`), `tEnd = max(prev.tEnd, ev.tEnd)`, `confidence = max(prev.confidence, ev.confidence)`.
   - **Расширение или неполное затухание (подстрока или подмножество слов):** например, караоке-добор слов `"мы"` -> `"мы один человек"` или частичное исчезновение фразы в конце показа. Всегда сохраняется **более длинный / полный текст**, `tEnd` и `confidence` обновляются до максимума.
   - **Небольшие опечатки OCR (fuzzy match):** применяется только если обе нормализованные строки длиннее 4 символов (`length > 4`), разница их длин `<= 2` и коэффициент сходства последовательностей (SequenceMatcher ratio / сходство Левенштейна) `>= 0.82`. В этом случае **сохраняется вариант с большей уверенностью распознавания (`confidence`)**; при равной `confidence` выбирается более длинная строка, иначе сохраняется существующий текст трека. `tEnd` и `confidence` обновляются до максимума.
4. **Финальная очистка:** подряд идущие треки с одинаковым нормализованным текстом схлопываются, сохраняя строго хронологический порядок появления фраз (`order by tStart`).

---

## 4. Скоринг и ранжирование

Перед объединением все каналы нормализуются через Min-Max по всем кандидатам для каждого запроса в диапазон `[0.0, 1.0]`:

`min_max_norm(x_i) = (x_i - min(x)) / max(max(x) - min(x), 1e-9)`

### 4.1. Текстовый профиль (`v1.x.x-mobile`)
`score = $w_dense * min_max_norm(cosine) + $w_bm25 * min_max_norm(bm25)`

### 4.2. Мультимодальный профиль (`v2.x.x-mobile` / `v3.x.x-mobile`)
1. Посчитать 4 канала скоров: `s0 = BM25/FTS5`, `s1 = cosine(q, vec_meta)`, `s2 = cosine(q, vec_ocr)`, `s3 = cosine(q, vec_asr)`.
2. Нормализовать каждый канал по текущему запросу в `[0, 1]` (`min-max`).
3. Сформировать `channel_mask` `[n_docs, 4]` (`bool`): столбцы 0 и 1 всегда `true`, столбец 2 = `ocr_text.isNotBlank()`, столбец 3 = `asr_text.isNotBlank()`.
4. Прогнать `gated_attention_fusion.onnx`:
   - Входы: `query_emb` `[n_queries, 384]` (`float32`), `channel_scores` `[n_queries, n_docs, 4]` (`float32`), `channel_mask` `[n_docs, 4]` (`bool`).
   - Выход: `fused_scores` `[n_queries, n_docs]` (`float32`).

---

## 5. Эталонные алгоритмы и контракты на Kotlin

Ниже приведены эталонные контракты логики вычислений и препроцессинга на Kotlin (конкретные библиотеки рантайма ONNX и токенизатора подключаются клиентом в актуальных версиях).

### 5.1. Контракт текстового энкодера и нормализации
```kotlin
package com.memeorganizer.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.LongBuffer
import kotlin.math.max

class TextEmbeddingEngine(private val session: OrtSession, private val env: OrtEnvironment) {

    companion object {
        const val MAX_SEQ_LEN = $max_sequence_length
        const val EMBEDDING_DIM = $embedding_dimension
        const val QUERY_PREFIX = "$q_prefix"
        const val PASSAGE_PREFIX = "$p_prefix"
        const val WEIGHT_DENSE = ${w_dense}f
        const val WEIGHT_BM25 = ${w_bm25}f
    }

    fun encode(inputIds: LongArray, attentionMask: LongArray): FloatArray {
        require(inputIds.size == MAX_SEQ_LEN) { "inputIds must have size $$MAX_SEQ_LEN" }
        require(attentionMask.size == MAX_SEQ_LEN) { "attentionMask must have size $$MAX_SEQ_LEN" }

        val shape = longArrayOf(1, MAX_SEQ_LEN.toLong())
        val tIds = OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), shape)
        val tMask = OnnxTensor.createTensor(env, LongBuffer.wrap(attentionMask), shape)

        val inputs = mapOf("input_ids" to tIds, "attention_mask" to tMask)
        session.run(inputs).use { result ->
            val tensor = result[0].value as Array<FloatArray>
            return tensor[0]
        }
    }

    fun cosineSimilarity(v1: FloatArray, v2: FloatArray): Float {
        var dot = 0f
        for (i in 0 until EMBEDDING_DIM) dot += v1[i] * v2[i]
        return dot
    }

    fun minMaxNormalize(scores: FloatArray): FloatArray {
        if (scores.isEmpty()) return scores
        val minVal = scores.min()
        val maxVal = scores.max()
        val diff = max(maxVal - minVal, 1e-9f)
        return FloatArray(scores.size) { i -> (scores[i] - minVal) / diff }
    }
}
```

### 5.2. Реализация BM25Okapi на чистом Kotlin
```kotlin
package com.memeorganizer.ml

import kotlin.math.ln

class SimpleBm25Engine(
    documents: List<String>,
    private val k1: Double = 1.5,
    private val b: Double = 0.75,
    private val epsilon: Double = 0.25
) {
    private val tokenRegex = Regex("[^\\p{L}\\p{N}_]+")
    private val docTokens: List<List<String>> = documents.map { tokenize(it) }
    private val docLengths: IntArray = docTokens.map { it.size }.toIntArray()
    private val avgDocLen: Double = if (docLengths.isNotEmpty()) docLengths.average() else 0.0
    private val idf: Map<String, Double> = computeIdf(documents.size)

    fun tokenize(text: String): List<String> =
        tokenRegex.split(text.lowercase()).filter { it.length >= 2 }

    private fun computeIdf(corpusSize: Int): Map<String, Double> {
        val docFreq = HashMap<String, Int>()
        for (tokens in docTokens) {
            for (t in tokens.toSet()) docFreq[t] = (docFreq[t] ?: 0) + 1
        }
        val rawIdf = HashMap<String, Double>()
        val negativeWords = ArrayList<String>()
        var idfSum = 0.0
        for ((word, freq) in docFreq) {
            val score = ln((corpusSize - freq + 0.5) / (freq + 0.5))
            rawIdf[word] = score
            idfSum += score
            if (score < 0) negativeWords.add(word)
        }
        val averageIdf = if (rawIdf.isNotEmpty()) idfSum / rawIdf.size else 0.0
        val epsValue = epsilon * averageIdf
        for (word in negativeWords) rawIdf[word] = epsValue
        return rawIdf
    }

    fun scoreAll(query: String): FloatArray {
        val qTokens = tokenize(query)
        val scores = FloatArray(docTokens.size)
        for (i in docTokens.indices) {
            val dTokens = docTokens[i]
            val dLen = docLengths[i]
            val tf = HashMap<String, Int>()
            for (t in dTokens) tf[t] = (tf[t] ?: 0) + 1
            var sum = 0.0
            for (qt in qTokens) {
                val freq = tf[qt] ?: continue
                val wordIdf = idf[qt] ?: continue
                val num = freq * (k1 + 1.0)
                val den = freq + k1 * (1.0 - b + b * dLen / avgDocLen)
                sum += wordIdf * (num / den)
            }
            scores[i] = sum.toFloat()
        }
        return scores
    }
}
```

---

## 6. Проверка интеграции (`smoke_test_pack.json`)
- `samples`: эталонные `input_ids`, `attention_mask` и 384D эмбеддинги (проверка токенизатора и энкодера).
- `similarity_tests`: косинусное сходство между запросом и пассажами.
- `hybrid_ranking_tests`: эталонный расчет Dense, BM25, Min-Max нормализации и гибридного ранжира.
- `fusion_tests`: эталонный расчет `fused_scores` для `gated_attention_fusion.onnx`.
- `ocr_tests`:
  - `yolo_detector_and_rec_real_scene`: реальный кадр с надписью `шестьдесят девять центов` для верификации Letterbox + YOLO11n + Line Merge + PP-OCRv5 Rec.
  - `spatial_line_clustering_merge`: проверка 2D-склейки боксов слов в строки.
  - `chronological_track_accumulation`: проверка закрытия трека по окну `1.5` с, расширения караоке и выбора текста с большей `confidence` при различиях OCR.
- `asr_tests`: тест на тишину и речевой тест фразы `и сказки конец` для NeMo CTC.
$prov_section