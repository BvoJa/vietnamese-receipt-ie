# Vietnamese Receipt Information Extraction

Photograph a Vietnamese receipt, get structured JSON back:

```json
{
  "SELLER": "NHÀ SÁCH GD-TC CẨM PHẢ",
  "SELLER_ADDRESS": "ĐC: 212 Đường Trần Phú - Cẩm Phả",
  "TIMESTAMP": "2020-08-15 09:05",
  "TOTAL_COST": 42000
}
```

End-to-end pipeline for the four MC-OCR fields — **PaddleOCR / VieSVTR** for reading the page,
**Qwen3-VL** (LoRA) for extracting the fields, schema validation and OCR grounding before anything
is returned, and a TensorRT-LLM serving path for latency.

## Why the OCR stage is not optional

Receipts are photographs: rotated, skewed, cropped by the cashier's hand, unevenly lit, with
handwritten totals. A vision-language model alone reads most of them, but it invents or misplaces
digits on exactly the fields that matter. The pipeline therefore keeps OCR text **with its
coordinates** and hands both the image and the spatial text to the model, so totals and dates can be
checked against what was actually read on the page.

## Pipeline

```mermaid
flowchart TD
  A[Receipt photo] --> B[Preprocessing: EXIF, conservative crop, deskew, orientation]
  B --> C[OCR: PP-OCRv5 detection + recognition, boxes and confidence]
  C --> D[SHA256-keyed OCR cache]
  D --> E[Qwen3-VL + LoRA: image + OCR lines with coordinates]
  E --> F[Schema validation: Pydantic, Decimal, datetime]
  F --> G[OCR-grounded checks: does the value appear on the page?]
  G --> H[Structured record + per-field boxes]
  H --> I[FastAPI + SQLite: inference, history, corrections]
```

1. **Preprocessing** (`preprocessing.py`) — apply EXIF orientation, crop conservatively around the
   paper, deskew, and fix 0/90/180/270 document and text-line orientation.
2. **OCR** (`ocr.py`, `viesvtr_ocr.py`) — PaddleOCR 3.3.2 with `PP-OCRv5_server_det` detection,
   `latin_PP-OCRv5_mobile_rec` recognition (or **VieSVTR v7** ONNX recognition), plus
   `PP-LCNet_x1_0_doc_ori` / `textline_ori` for orientation. Results are cached by image SHA256 so a
   re-run never re-reads the same page.
3. **Extraction** (`vlm.py`) — Qwen3-VL with a LoRA adapter receives the processed image and the OCR
   lines with boxes, and emits the four fields as JSON.
4. **Validation** (`validation.py`, `schema.py`) — Pydantic models, date and amount normalisation,
   and OCR-grounded verification: a value that the OCR never saw is flagged instead of returned
   silently.
5. **Serving** (`api.py`, `storage.py`) — FastAPI endpoints and SQLite persistence, including an
   audit trail of manual corrections.

## Models

| Role | Model |
|---|---|
| Document / text-line orientation | `PP-LCNet_x1_0_doc_ori`, `PP-LCNet_x1_0_textline_ori` |
| Text detection | `PP-OCRv5_server_det` |
| Text recognition | `latin_PP-OCRv5_mobile_rec` (PaddleOCR) or VieSVTR v7 ONNX |
| Field extraction | `Qwen/Qwen3-VL-4B-Instruct`, pinned revision `ebb281e…`, LoRA adapter |
| Serving optimisation | TensorRT-LLM, INT4 AWQ engine, NVIDIA L4 |

The reported benchmark run below used the **2B** checkpoint with a one-epoch LoRA; the CLI default is
the pinned 4B checkpoint. VieSVTR is vendored with its license and provenance file — its upstream
terms are non-commercial (see [`docs/viesvtr.md`](docs/viesvtr.md)).

## Data and split

* **Dataset:** MC-OCR 2021 Vietnamese receipts (`tuananh35/mc-ocr-2021` on Kaggle), images that have
  ground truth only.
* **Audit:** 1,091 images checked for duplicate or contradictory labels before any split.
* **Leakage-safe split:** images are grouped by transitive near-duplicate groups (150 groups) and the
  split is made across groups, so the same shop's receipt cannot appear in both train and test.
  `prepare` refuses to continue on an unauditable label set.
* **Test set:** 327 receipts.

The dataset itself is not redistributed here. `scripts/download_mcocr.py` downloads an archive from
the URL supplied with your dataset access and verifies its SHA256 before unpacking.

## Results (327 test receipts)

| Metric | Value |
|---|---|
| Macro field-level normalised EM | **70.95%** |
| Mean end-to-end latency | **594 ms** |
| Speed-up vs PyTorch FP16 | **9.6×** |
| Active VRAM | **~4.4 GiB** (**27%** lower) |

Normalised EM is computed per field after date/amount normalisation, so `42.000đ` and `42000` agree;
it is not raw string matching. Latency is measured on the TensorRT-LLM INT4 AWQ path on an L4,
excluding model build. The earlier 3-epoch 2B run (`docs/version4.md`) scored 38.10% macro EM / 1.36%
document EM, and its error analysis is what motivated matching training and inference inputs
exactly.

## Repository layout

```
src/receipt_ie/
  preprocessing.py   EXIF, crop, deskew, orientation
  ocr.py             PaddleOCR engine, caching, polygons
  viesvtr_ocr.py     VieSVTR v7 ONNX recognition backend
  vlm.py             Qwen3-VL loader, LoRA adapter, prompt, decoding
  pipeline.py        image -> validated record
  validation.py      date/amount normalisation, OCR grounding
  schema.py          Pydantic models for the four fields
  evaluation.py      field/document EM, CER, JSON validity, latency
  data.py            label audit and group-disjoint split
  api.py, storage.py FastAPI service and SQLite history/corrections
  cli.py             prepare / ocr / infer / evaluate / score
configs/             Kaggle training and baseline configurations
docs/                model stack, version notes, verification log, VieSVTR
scripts/             dataset download, Kaggle kernels, Modal TensorRT deploy
tests/               data, OCR, validation, evaluation, API
Dockerfile           CPU/GPU service image on port 8000
Dockerfile.trt       TensorRT-LLM image for the INT4 engine
```

## Quick start

```bash
uv sync --frozen --extra ocr --extra vlm --extra serve --extra dev
pytest -q
```

Build the split, cache OCR, run one receipt:

```bash
receipt-ie prepare --csv labels.csv --images images/ --output artifacts/split
receipt-ie ocr --manifest artifacts/split/test.jsonl --output artifacts/ocr
receipt-ie infer photo.jpg --adapter artifacts/lora --output out.json
```

Score a saved run without loading any model — useful for re-scoring and for CI:

```bash
receipt-ie evaluate --manifest artifacts/split/test.jsonl --output artifacts/eval --adapter artifacts/lora
receipt-ie score --truth artifacts/split/test.jsonl --predictions artifacts/eval/predictions.jsonl --output artifacts/score
```

Serve the API:

```bash
uvicorn receipt_ie.api:create_app --factory --host 127.0.0.1 --port 8000
# GET  /health
# POST /extract                      multipart image upload
# GET  /receipts/{receipt_id}
# PUT  /receipts/{receipt_id}/corrections
```

`docker build -f Dockerfile .` produces the same service image; `Dockerfile.trt` builds the
TensorRT-LLM variant used for the latency numbers. `--quantize` opts into NF4 kernels (the main
FP16 baseline does not use them, and the NF4 attempt hit a native crash).

## Design notes

* **Same input in training and inference.** Earlier versions trained without middle OCR lines but
  inferred with all of them, and the mismatch showed up as dropped totals. Input preparation is now
  shared.
* **Grounded, not guessed.** A field that cannot be matched against OCR text is surfaced for review
  instead of being written into the record as fact.
* **Deterministic scoring.** `score` takes saved JSONL, so metric changes can be re-run and audited
  without GPU time; error records are written per field.
* **Corrections are data.** The API stores edits per receipt, which is what a human-in-the-loop
  workflow needs before any of this reaches a ledger.

## Limitations

* Four fields only; line items, tax breakdowns and payment method are out of scope.
* Handwriting and heavily crumpled receipts remain the dominant error source; OCR confidence is a
  heuristic signal, not a calibrated probability.
* The 70.95% figure is from one 327-receipt test split in this pipeline; it is not comparable to
  leaderboard numbers produced with different splits or scoring.
* The Docker runtime is documented but was not part of the benchmark evidence — the measured numbers
  come from the Kaggle/Modal GPU runs recorded in `docs/`.
