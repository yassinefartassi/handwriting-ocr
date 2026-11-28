# Handwriting OCR: a CRNN trained from scratch, served in Java

[![CI](https://github.com/yassinefartassi/handwriting-ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/yassinefartassi/handwriting-ocr/actions/workflows/ci.yml)
![Java 21](https://img.shields.io/badge/Java-21-orange) ![Spring Boot 4.1](https://img.shields.io/badge/Spring%20Boot-4.1-green) ![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.23-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-CRNN%20%2B%20CTC-red)

Reads handwritten English: one line or a whole page photo. The network is a **CRNN + CTC model trained from
scratch** in PyTorch (6.2M parameters), exported to ONNX and served by a **Spring Boot** app through **ONNX
Runtime**. A dictionary step scored by the model's own probabilities fixes doubtful words, and a classic
computer-vision step splits page photos into lines. No cloud API, no pretrained OCR model.

![Web UI](docs/demo.gif)

**On the IAM handwriting test set it reaches 5.1% character error rate.** On the 300 test lines where all
engines were compared, it beats Microsoft's pretrained TrOCR-small, a model 10× larger (5.3% vs 6.6%), and is
far ahead of Tesseract (43.9%).

## Results

All numbers are on the **IAM handwriting test set** (writers never seen in training). CER = character error
rate, WER = word error rate; lower is better.

**Against other OCR engines**, on the same 300 test lines:

| Model | Parameters | CER | WER |
|---|---|---|---|
| Tesseract (made for printed text) | — | 43.9% | 85.8% |
| TrOCR-small (Microsoft, pretrained transformer) | ~62M | 6.6% | 15.8% |
| **This CRNN alone** | **6.2M** | 7.3% | 25.0% |
| **This CRNN + dictionary correction** | **6.2M** | **5.3%** | **16.6%** |

**Full test set** (2,915 lines):

| Pipeline | CER | WER |
|---|---|---|
| CRNN alone (greedy CTC decoding) | 7.14% | 23.97% |
| + dictionary of the IAM training words (6.7k) | 5.86% | 18.14% |
| **+ IAM words and the 100k most common English words** | **5.11%** | **15.48%** |

The dictionary size and scoring weights were chosen on the validation set, and the test set was scored once.
On validation the larger dictionaries kept helping (IAM words only 3.99% CER → +20k 3.60% → +50k 3.45% →
+100k 3.39%), as fewer validation words fall outside the dictionary (14.8% → 1.8%). With the final
dictionary, 1.4% of test words are not in it.

**Where it still fails** ([`docs/error_analysis.json`](docs/error_analysis.json), CRNN alone): error rate is
6.1% on lowercase letters, but 20.3% on capitals and 34.6% on digits, which are rare in IAM. The most common
confusions are look-alike letters in joined writing: a→o (224), o→a (168), u→n (115), s→r, r→s. One test line
in five is read perfectly.

| Training (Kaggle GPU, 40 epochs) | The 8 worst test lines |
|---|---|
| ![training curves](docs/training_curves.png) | ![worst lines](docs/worst_lines.png) |

## How it works

```mermaid
flowchart LR
    A[Photo of a page] --> B[LineSegmenter<br/>flatten lighting · deskew<br/>erase ruling · cut lines]
    L[Photo of a line<br/>or drawing] --> C
    B --> C[LinePreprocessor<br/>gray · height 64 · invert]
    C --> D[CRNN on ONNX Runtime<br/>CNN → BiLSTM → 80 classes]
    D --> E[CTC decoding<br/>text + confidence per letter]
    E --> F[WordCorrector<br/>candidates ≤ 2 edits<br/>scored by CTC + dictionary]
    F --> G[JSON API / web UI]
```

- **Model** ([`python/ocr_model.py`](python/ocr_model.py)): 6 convolution blocks turn a 64-pixel-high line into
  one feature vector per 4-pixel column, a 2-layer bidirectional LSTM reads them in context, and a softmax gives
  each column a probability for 79 characters + "blank". Trained with **CTC loss**, so no character positions
  are needed, only the line's text. Augmentation: stretching, shearing, rotation, thicker/thinner strokes, ink
  intensity. Trained on a Kaggle GPU with [`train_crnn_kaggle.ipynb`](train_crnn_kaggle.ipynb).
- **Java = Python, exactly**: the Java preprocessing reproduces Pillow's bilinear resize and grayscale formula,
  so the ONNX model sees the same pixels as in training. Tests check that Java reads 6 reference lines exactly
  like Python, and that its CTC maths matches PyTorch to 0.0001.
- **Dictionary correction** ([`WordCorrector.java`](java/src/main/java/org/yassine/ocr/recognition/WordCorrector.java)):
  for each word read, dictionary words within 2 edits are found with a SymSpell-style "deletes" index (a sorted
  array of 64-bit keys: 26 MB for 100k words). Each candidate is scored with the **CTC probability of that word
  over the image columns it came from**, plus a dictionary bonus and a word-frequency prior. The word as read is
  always a candidate, so names the model sees clearly are kept.
- **Page photos** ([`LineSegmenter.java`](java/src/main/java/org/yassine/ocr/recognition/LineSegmenter.java)):
  no model needed. Divide by the estimated paper brightness (shadows disappear), find the tilt that makes rows
  of ink sharpest, erase notebook ruling and margins, group pieces of ink into lines from the horizontal ink
  profile, and give each line an image with only its own ink.

## Run it

**With Docker** (nothing else to install):

```bash
docker compose up --build
```

Then open **http://localhost:8080**: draw a line, or upload a photo of a line or a whole page.

**Without Docker** (Java 21 and Maven):

```bash
cd java
mvn spring-boot:run
```

## API

| Endpoint | Input | Returns |
|---|---|---|
| `POST /api/recognize/line` | multipart `image`: one line | text, raw reading, confidence per letter, corrected words, timings |
| `POST /api/recognize/page` | multipart `image`: a page photo | the page text, and for each line its outline in the photo and its result |
| `GET /api/model` | — | characters known, input size, correction settings |

```bash
curl -F image=@samples/line_1.png http://localhost:8080/api/recognize/line
```

Response (shortened; timings depend on the machine):

```json
{
  "text": "I don't think he will storm the charts with this one , but it 's a good start .",
  "rawText": "I don't thinu he will storm the charts with this one , but it 's a good start .",
  "changes": [{ "read": "thinu", "corrected": "think" }],
  "characters": [{ "value": "I", "confidence": 0.99 }, "…"],
  "confidence": 0.95,
  "preprocessMs": 6, "inferenceMs": 94, "correctionMs": 3
}
```

## Reproduce the results

Python 3.13, PyTorch; the IAM lines are downloaded from Hugging Face
([Teklia/IAM-line](https://huggingface.co/datasets/Teklia/IAM-line)) on first use.

| Step | Script | Output |
|---|---|---|
| Look at the data | `python/explore.py` | `docs/samples.png` |
| Baselines | `python/baselines.py` | `docs/baselines.json` |
| Train (Kaggle GPU) | `train_crnn_kaggle.ipynb` (or `python/train.py`) | `model/crnn.pt`, `docs/crnn.json` |
| Error analysis | `python/analyze.py` | `docs/error_analysis.json`, `docs/worst_lines.png` |
| Export to ONNX | `python/export_onnx.py` | `model/crnn.onnx`, `model/model_info.json`, `samples/` |
| Tune the dictionary | `python/correct.py` | `model/lexicon.txt`, `docs/correction.json` |
| Java reference answers | `python/correction_samples.py` | `samples/expected.json`, `samples/ctc_cases.json` |

## Tests

29 JUnit tests, run by GitHub Actions on every push, which then builds the Docker image and reads a sample line
through the API:

- **Python parity**: preprocessing, CTC decoding and dictionary correction give exactly Python's results on
  6 reference lines; CTC probabilities match PyTorch on 125 random cases.
- **Dictionary**: candidate search, case handling, unknown words kept, misread quote marks left alone.
- **Page photos**: tilted and unevenly lit pages, lines that almost touch, notebook ruling, a blank page, a
  single-line photo, and a whole page read line by line within 15% of each line read alone.

## Limitations

- Trained only on IAM: about 650 writers of English, mostly lowercase joined writing, scanned on white paper.
  Capitals, digits, unusual handwriting styles and phone photos are noticeably harder.
- Only the 79 characters in IAM can be read (no `$`, `@`, `%`, accents).
- Page mode expects one column of roughly horizontal lines.

## Roadmap

- **v2**: retrain with synthetic lines in many handwriting fonts and photo effects, for capitals and real photos.
- **v3**: an AI judge (vision LLM, local or API) that estimates accuracy on handwriting with no known text,
  itself checked against IAM's true text first.
- **v4**: reinforcement-learning fine-tuning (self-critical sequence training) that optimizes the error rate
  directly.
- **v5**: Arabic.

## Credits and data licences

- **IAM Handwriting Database**: U. Marti and H. Bunke, *The IAM-database: an English sentence database for
  offline handwriting recognition*, IJDAR 5, 39–46 (2002). Used through
  [Teklia/IAM-line](https://huggingface.co/datasets/Teklia/IAM-line); IAM's terms of use apply (non-commercial
  research). The 6 reference lines in `samples/` and the images in `docs/` come from IAM.
- **Word list**: [`model/wordlist_en.txt`](model/wordlist_en.NOTICE.md), from
  [wordfreq](https://github.com/rspeer/wordfreq) by Robyn Speer, CC BY-SA 4.0.
- Baselines: [Tesseract](https://github.com/tesseract-ocr/tesseract) and
  [TrOCR](https://huggingface.co/microsoft/trocr-small-handwritten).
