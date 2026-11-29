# V4 OCR: Paddle detection + VieSVTR v7 recognition

## Scope and provenance

Replace only text recognition. Keep the V4 764/327 group split, Qwen3-VL-2B, fresh LoRA, one epoch and all VLM budgets/hyperparameters. Use Paddle PP-OCRv5_server_det with the previous OCR-pipeline detection settings (min side 64, threshold 0.3, box threshold 0.6, unclip 1.5). Preserve document orientation and text-line orientation classifiers; neither classifier recognizes text. Do not instantiate PaddleOCR's recognition pipeline/model.

Use PaddleX `CropByPolys` to crop/rectify detected quadrilaterals, correct upside-down text lines with the existing line-orientation classifier, convert BGR crops to RGB, then call the official `viesvtr.infer.OnnxRecognizer` wrapper through `from_pretrained`. Output stays `OCRDocument`/`OCRLine`: text, polygon, recognition confidence and reading-order line ID. Keep detection scores, line orientations, providers and per-document stage timings in preprocessing metadata.

Official model repository: <https://huggingface.co/ngocthua830/viesvtr>, pinned commit `61bcfb92a1010a01b8d7ed59961419667abe655f`. This repository has no installable Python package metadata. Its four source files are therefore vendored byte-for-byte at `src/receipt_ie/_vendor/viesvtr/`; retain LICENSE and SHA256 provenance. Do not use a similarly named unofficial PyPI package. Only ONNX inference is used; the vendor's optional Torch backend is not called.

## Dependencies and execution

```bash
uv sync --frozen --extra ocr --extra viesvtr --extra vlm --extra serve --extra dev
```

The `viesvtr` extra includes ONNX Runtime CPU 1.20.1 and Hugging Face Hub. The model downloads once from the pinned revision. The Docker build includes this extra; `RECEIPT_OCR_BACKEND=viesvtr` selects the engine in the API. CLI inference/OCR accepts `--ocr-backend viesvtr`. Configure Qwen model/adapter independently, as before.

Kaggle installs ONNX Runtime **GPU** 1.20.2 in the isolated Paddle CUDA 12.6 environment, excluding the CPU ONNX Runtime package from that environment. This release matches CUDA 12.x/cuDNN 9; do not blindly upgrade to wheels requiring newer CUDA. CUDA library paths are passed only to the Paddle/ORT subprocess, never the torchrun process. CPU and GPU ONNX Runtime distributions must not coexist in a single environment. Sources: [ORT CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

Each GPU owns an independent detector, orientation classifiers and official ONNX recognizer. A persistent worker thread constructs and runs its native predictors; they never migrate between newly-created threads. Batch documents across two GPU workers and preserve their input order. The wrapper remains single-line inference; do not claim a batched VieSVTR forward pass.

## Cache regeneration

Set `ocr_backend=viesvtr` and `reuse_v3_cache=false` in the V4 config. Use a fresh output/cache root. The signature includes the VieSVTR commit, detector/settings, crop method, orientation, runtime version and preprocessing version. Old Paddle-recognition cache keys cannot match. Rebuild all 1091 retained images, not only the test subset. Old caches may remain on disk for history but are not used as recognized text.

An OCR-only run is available to produce a reviewable cache/quality report before allocating VLM training time:

```bash
python scripts/build_kaggle_kernel.py \
  --output artifacts/kaggle/kernel-v4-viesvtr-ocr \
  --script scripts/kaggle_train.py --config configs/kaggle_train_2b_v4.json \
  --slug vietnamese-receipt-qwen3-vl-2b-lora-v4 \
  --title 'Vietnamese Receipt Qwen3 VL 2B LoRA V4' \
  --baseline-output /kaggle/working/train_2b_v4_viesvtr --gpu-ocr --ocr-only
kaggle kernels push -p artifacts/kaggle/kernel-v4-viesvtr-ocr --accelerator NvidiaTeslaT4 -t 21600
```

Do not pass `--reuse-v3-output`. Remove `--ocr-only` for the complete one-epoch VLM run: train-only OCR quality checks still execute before fine-tuning. An existing valid new cache can be supplied with `scripts/kaggle_train.py --ocr-cache PATH`; manifests must be regenerated for the current mounted image paths.

## Train-only OCR quality

Select 12 documents from the training manifest with seed 42; never choose samples from the test set. Save page overlays, complete OCR text/confidence/boxes, expected field values and heuristic evidence coverage. Separately rectify the aligned annotated line polygons on the original images and measure the official recognizer's micro CER/exact match. This isolates recognition; it is **not** detector+recognizer end-to-end CER. Unaligned annotations are reported, not guessed; failed crops remain in the scored-line denominator.

A missing/nonempty-text sanity check prevents VLM training on an empty OCR result. The report has no tuned accuracy threshold and no claim of clean generalization. Inspect `ocr_quality/summary.json`, `sample_documents.jsonl`, `annotated_line_predictions.jsonl` and overlays before interpreting quality. Local smoke tests use the actual pinned ONNX model, not fake text predictions.

## Leakage and license: material limitations

The model card declares MC-OCR among its recognition pretraining sources. It says the publisher's MC-OCR test split was excluded, but provides no image/hash training manifest or exact mapping to our documents. Our 70/30 split is drawn from the MC-OCR labeled training corpus. Consequently recognizer exposure to downstream test images/text is possible and cannot be excluded. A disjoint VLM train/test split does not undo upstream OCR exposure.

Record `benchmark_integrity` in cache and evaluation metadata; `clean_end_to_end_benchmark=false`. Describe scores as this pipeline's performance on the chosen split, not an uncontaminated held-out OCR/generalization benchmark. To establish a clean benchmark, obtain the recognizer's training image manifest and remove overlaps, or use independently collected invoices / a recognizer trained without this corpus. Do not silently change the agreed split or claim that the publisher's 521-line result proves our test is clean.

The official **source code and weights** use CC BY-NC 4.0. Research/non-commercial deployment only; commercial deployment needs appropriate permission or replacement. See bundled LICENSE and the [model card](https://huggingface.co/ngocthua830/viesvtr).

## Timing and metrics

Report cold OCR cache-building wall time separately from evaluation cache lookup. Per-document metadata separates orientation, detection, rectification, line orientation and recognition. Evaluation reports mean/p50/p95 for OCR and VLM stages independently; failed VLM calls retain their OCR evidence and elapsed stage times. The original full-document metrics/failure accounting remain unchanged. Confidence is the official wrapper's mean nonblank CTC-step probability, not a calibrated probability.

Initial Kaggle OCR-only attempt failed before inference: PyPI has no Linux cp311 GPU wheel for ORT 1.20.1. GPU 1.20.2 has the verified Linux cp311 wheel and remains in the CUDA 12.x/cuDNN 9 release family. CPU deployment stays at the locally tested CPU 1.20.1. Builder now dry-resolves ORT GPU dependencies before downloading the large Paddle wheel. No OCR/VLM result is reported from that failed setup attempt.
