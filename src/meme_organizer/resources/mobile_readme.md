# Meme Organizer Mobile ML Engine (ONNX)

Пакет для локального поиска мемов и видеореакций в Android-приложении. Поддерживает профили поставки:
- `v1.x.x-mobile` (`multilingual-e5-small-finetuned`): текстовый поиск (Dense + BM25).
- `v2.0.x-mobile` (`multimodal-v3`): 4-канальный мультимодальный поиск (BM25 + Meta + PP-OCR DBNet + GigaAM-CTC ASR) с `gated_attention_fusion.onnx`.
- `v2.1.x-mobile` (`multimodal-v4`): высокоскоростной 4-канальный мультимодальный поиск с **YOLO11n-Text OCR** (Zero-OpenCV) + GigaAM-CTC ASR + переобученный `gated_attention_fusion.onnx`.

## 1. Состав пакета

### Базовые компоненты
Все ONNX-модели в бандле предоставляются с ONNX IR версии <= 9 для нативной совместимости с `onnxruntime-android:1.17.1` и `sherpa-onnx:1.10.37`.
- `text_encoder_int8.onnx` — модель `$model_name` в формате ONNX (Dynamic INT8, IR v9).
  - Mean Pooling и L2-нормализация встроены в ONNX-граф.
  - Входы: `input_ids` `[batch, $max_sequence_length]` (`int64`), `attention_mask` `[batch, $max_sequence_length]` (`int64`).
  - Выход: `sentence_embedding` `[batch, $embedding_dimension]` (`float32`), L2-норма = `1.0`.
- `tokenizer/` — файлы токенизатора (`tokenizer.json`, `tokenizer_config.json`).
- `preset_manifest.json` — параметры модели, токенизации, формулы скоринга, требования к совместимости `compatibility` (`min_app_version`, `min_app_version_code`), список `components` с SHA-256 и метрики сборки (`schema_version: $schema_version`).
- `smoke_test_pack.json` — эталонные входы и выходы для тестов паритета (текст, гибридный ранжир, fusion, OCR, ASR).

### Мультимодальные компоненты
- `ocr/`:
  - В `v2.0.x-mobile`: `det.onnx` (PP-OCR DBNet детектор: BGR, resize с кратным 32, mean/std нормализация).
  - В `v2.1.x-mobile`: `det.onnx` (YOLO11n-Text детектор: RGB `[1, 3, 640, 640]`, нормализация `0.0..1.0`, zero-OpenCV).
  - `inference.onnx` (`cyrillic_PP-OCRv5_mobile_rec_onnx`): высота 48, padding, нормализация `[-1, 1]`, CTC greedy decoding по `dict.txt`.
- `asr/` — `GigaAM-CTC` (`model.int8.onnx` + `tokens.txt` для `sherpa-onnx:1.10.37` NeMo CTC: `sherpa-onnx` сам строит 80-dim log-mel fbank из 16 kHz mono float32 PCM, `blank_id` = последний токен в `tokens.txt`, чанкинг длинного аудио фиксированными окнами по 20–30 с на стороне клиента).
- `gated_attention_fusion.onnx` — Query-Conditioned Attention Gate (единый ONNX-файл, ~0.1 МБ).

---

## 2. Спецификация видео-индексации и частоты кадров (FPS)

При индексации видео/GIF в фоновом режиме (`WorkManager`):
- **Рекомендуемая частота выборки кадров:**
  - Для коротких мемов (до 5 секунд): равномерная выборка 3 ключевых кадров (`uniform_3`).
  - Для длинных видео: выборка **2–3 кадров в секунду** (интервал 300–500 мс).
- **Дедупликация:**
  - Для экономии батареи и CPU перед запуском детектора рекомендуется проверять схожесть соседних кадров через разностный хеш (dHash) или отбрасывать дубликаты строк между последовательными кадрами.
- **Аудио-сегментация (GigaAM-CTC):**
  - Аудиодорожка извлекается в 16 kHz mono float32 PCM.
  - Разбивается на последовательные чанки по 20–25 секунд без перекрытия.
  - Каждый чанк транскрибируется через `sherpa-onnx`, суммарный текст идет в `asr_text`, а чанки сохраняются с временной меткой начала.

---

## 3. Спецификация OCR: YOLO11n-Text (Zero-OpenCV)

В релизе `v2.1.x-mobile` детектор текста заменен на `yolo11n-text.int8.onnx`. Он полностью выполняется на Android без громоздких нативных зависимостей OpenCV.

### 3.1. Входной тензор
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

### 3.5. Горизонтальное объединение слов в строки (SpatialLineClusterer на Kotlin)
В релизе `v3.0.0-mobile` перед вызовом распознавателя слова группируются в цельные фразы и строки. Это сокращает количество кропов в 2–2.5 раза и обеспечивает контекстное распознавание целых предложений.

```kotlin
fun clusterAndMergeLines(
    boxes: List<DetectedBox>,
    yThresholdRatio: Float = 0.6f,
    xGapMultiplier: Float = 2.0f
): List<DetectedBox> {
    if (boxes.isEmpty()) return emptyList()

    // 1. Сортируем боксы сверху вниз по Y1, затем слева направо по X1
    val sorted = boxes.sortedWith(compareBy({ it.y1 }, { it.x1 }))
    val lines = mutableListOf<MutableList<DetectedBox>>()

    for (box in sorted) {
        val boxH = box.y2 - box.y1
        val boxCenterY = (box.y1 + box.y2) / 2f
        var assigned = false

        for (line in lines) {
            val lineAvgH = line.map { it.y2 - it.y1 }.average().toFloat()
            val lineAvgCenterY = line.map { (it.y1 + it.y2) / 2f }.average().toFloat()
            val yDiff = kotlin.math.abs(boxCenterY - lineAvgCenterY)
            val thresholdY = lineAvgH * yThresholdRatio

            if (yDiff <= thresholdY) {
                line.add(box)
                assigned = true
                break
            }
        }
        if (!assigned) {
            lines.add(mutableListOf(box))
        }
    }

    // 2. Объединяем горизонтально близкие боксы внутри каждой линии
    val mergedBoxes = mutableListOf<DetectedBox>()
    for (line in lines) {
        val sortedWords = line.sortedBy { it.x1 }
        var cur = sortedWords[0]

        for (i in 1 until sortedWords.size) {
            val nextBox = sortedWords[i]
            val curH = cur.y2 - cur.y1
            val maxGap = curH * xGapMultiplier

            if (nextBox.x1 <= cur.x2 + maxGap) {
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

    return mergedBoxes.sortedBy { it.y1 }
}
```

### 3.6. Хронологический трекер субтитров (ChronologicalTrackAccumulator)
Для динамических видео и кинетических субтитров отслеживание ведется во временной последовательности:
1. Текстовые строки привязываются к временной метке кадра (`t_start, y`).
2. Для подавления дублирования строк на последовательных кадрах используется сравнение расстояния Левенштейна или сходства последовательностей:
   - Если строка с соседнего кадра совпадает с существующим активным треком по вертикальной координате Y (смещение менее 20 px) и схожести текста (более 0.82), трек продлевается во времени без дублирования текста.
   - Итоговый транскрипт видео формируется строго в порядке появления фраз во времени (`order by t_start`).

---

## 4. Скоринг и ранжирование

Перед объединением все каналы нормализуются через Min-Max по всем кандидатам для каждого запроса в диапазон `[0.0, 1.0]`:

`min_max_norm(x_i) = (x_i - min(x)) / max(max(x) - min(x), 1e-9)`

### 4.1. Текстовый профиль (`v1.x.x-mobile`)
`score = $w_dense * min_max_norm(cosine) + $w_bm25 * min_max_norm(bm25)`

### 4.2. Мультимодальный профиль (`v2.x.x-mobile`)
1. Посчитать 4 канала скоров: `s0 = BM25/FTS5`, `s1 = cosine(q, vec_meta)`, `s2 = cosine(q, vec_ocr)`, `s3 = cosine(q, vec_asr)`.
2. Нормализовать каждый канал по текущему запросу в `[0, 1]` (`min-max`).
3. Сформировать `channel_mask` `[n_docs, 4]` (`bool`): столбцы 0 и 1 всегда `true`, столбец 2 = `ocr_text.isNotBlank()`, столбец 3 = `asr_text.isNotBlank()`.
4. Прогнать `gated_attention_fusion.onnx`:
   - Входы: `query_emb` `[n_queries, 384]` (`float32`), `channel_scores` `[n_queries, n_docs, 4]` (`float32`), `channel_mask` `[n_docs, 4]` (`bool`).
   - Выход: `fused_scores` `[n_queries, n_docs]` (`float32`).

---

## 5. Пример интеграции на Kotlin

### 5.1. Зависимости (`build.gradle.kts`)
```kotlin
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.1")
    implementation("com.k2fsa.sherpa.onnx:sherpa-onnx:1.10.37")
}
```

### 5.2. Инференс текстового энкодера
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

### 5.3. Реализация BM25Okapi на чистом Kotlin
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
- `tokenization_tests`: эталонные `input_ids` и `attention_mask`.
- `embedding_tests`: эталонный срез 8 компонент и полный 384D вектор.
- `similarity_tests`: косинусное сходство между запросом и пассажами.
- `hybrid_ranking_tests`: эталонный расчет Dense, BM25, Min-Max нормализации и гибридного ранжира.
- `fusion_tests`: эталонный расчет `fused_scores` для `gated_attention_fusion.onnx`.
- `ocr_tests`: реальный кадр с надписью `шестьдесят девять центов` для верификации Letterbox + YOLO11n + Line Merge + PP-OCRv5 Rec.
- `asr_tests`: тест на тишину и речевой тест фразы `и сказки конец` для NeMo CTC.
$prov_section
