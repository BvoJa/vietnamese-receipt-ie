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

Pipeline for the four MC-OCR fields: **PaddleOCR / VieSVTR** reads the page, **Qwen3-VL** (LoRA)
extracts the fields, schema validation and OCR grounding run before anything is returned, and a
TensorRT-LLM path serves it.

## Why OCR stays in the loop

Receipts are photos: rotated, skewed, cropped by a thumb, unevenly lit, with handwritten totals. A
VLM alone reads most of them but misplaces digits on exactly the fields that matter, so OCR text is
kept **with its coordinates** and handed to the model next to the image — totals and dates can then be
checked against what was actually read.

## Pipeline

```mermaid
flowchart LR
  A[Photo] --> B[EXIF, crop, deskew, orientation]
  B --> C[PP-OCRv5 det + rec: text, boxes, confidence]
  C --> D[SHA256-keyed OCR cache]
  D --> E[Qwen3-VL + LoRA: image + OCR lines with boxes]
  E --> F[Pydantic schema, date/amount normalisation]
  F --> G[OCR-grounded checks]
  G --> H[JSON record + per-field boxes]
  H --> I[FastAPI + SQLite: extract, history, corrections]
```

| Role | Model |
|---|---|
| Orientation | `PP-LCNet_x1_0_doc_ori`, `PP-LCNet_x1_0_textline_ori` |
| Detection / recognition | `PP-OCRv5_server_det`, `latin_PP-OCRv5_mobile_rec`, or VieSVTR v7 ONNX |
| Extraction | `Qwen/Qwen3-VL-4B-Instruct` (pinned revision) + LoRA |
| Serving | TensorRT-LLM INT4 AWQ engine on an NVIDIA L4 |

The reported benchmark used the **2B** checkpoint with a one-epoch LoRA; the CLI default is the
pinned 4B. VieSVTR is vendored with its license and provenance — upstream terms are non-commercial
(see [`docs/viesvtr.md`](docs/viesvtr.md)).

## Data and split

MC-OCR 2021 (`tuananh35/mc-ocr-2021`, images with ground truth only). 1,091 images were audited for
duplicate or contradictory labels, then split by transitive near-duplicate groups (150 groups) so the
same shop cannot land in both train and test. Test set: 327 receipts. The dataset is not
redistributed; `scripts/download_mcocr.py` fetches an archive from your access URL and checks its
SHA256.

## Results (327 test receipts)

| Metric | Value |
|---|---|
| Macro field-level normalised EM | **70.95%** |
| Mean end-to-end latency | **594 ms** |
| Speed-up vs PyTorch FP16 | **9.6×** |
| Active VRAM | **~4.4 GiB** (**27%** lower) |

Normalised EM compares fields after date/amount normalisation, so `42.000đ` and `42000` agree; it is
not raw string matching. Latency is the TensorRT-LLM INT4 path on an L4, excluding engine build. The
earlier 3-epoch 2B run scored 38.10% macro EM / 1.36% document EM; its error analysis is why training
and inference now share identical input preparation.

## Layout

```
src/receipt_ie/   preprocessing, ocr, viesvtr_ocr, vlm, pipeline, validation, schema,
                  evaluation, data (audit + split), api, storage, cli
configs/          Kaggle training and baseline configurations
docs/             model stack, version notes, verification log, VieSVTR
scripts/          dataset download, Kaggle kernels, Modal TensorRT deploy
tests/            data, OCR, validation, evaluation, API
Dockerfile        service image on port 8000      Dockerfile.trt   TensorRT-LLM image
```

## Quick start

```bash
uv sync --frozen --extra ocr --extra vlm --extra serve --extra dev
pytest -q

receipt-ie prepare --csv labels.csv --images images/ --output artifacts/split
receipt-ie ocr     --manifest artifacts/split/test.jsonl --output artifacts/ocr
receipt-ie infer   photo.jpg --adapter artifacts/lora --output out.json
receipt-ie evaluate --manifest artifacts/split/test.jsonl --output artifacts/eval --adapter artifacts/lora
receipt-ie score   --truth artifacts/split/test.jsonl \
  --predictions artifacts/eval/predictions.jsonl --output artifacts/score

uvicorn receipt_ie.api:create_app --factory --host 127.0.0.1 --port 8000
# GET /health · POST /extract · GET /receipts/{id} · PUT /receipts/{id}/corrections
```

`score` takes saved JSONL, so metric changes can be re-run without GPU time; `--quantize` opts into
NF4 kernels (the FP16 baseline does not use them, and the NF4 attempt hit a native crash).

## Limitations

* Four fields only; line items, tax breakdowns and payment method are out of scope.
* Handwriting and crumpled receipts dominate the remaining errors; OCR confidence is a heuristic, not
  a calibrated probability.
* 70.95% comes from one 327-receipt split in this pipeline, not comparable to leaderboards with
  different splits or scoring.
* The measured latency numbers come from the Kaggle/Modal GPU runs in `docs/`; the Docker runtime was
  packaged but not part of that evidence.
