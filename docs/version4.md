# Version 4: one-epoch Qwen3-VL-2B LoRA

## Evidence from version 3

Version 3 completed 3 epochs on 944 train / 147 test. Test macro field EM was 38.10%, document EM 1.36%, JSON validity 96.60%. Three inference calls failed with CUDA OOM. Training context was 4096 but inference allowed 16384; training removed middle OCR lines, while inference used all lines. These observations justify making input preparation identical, but do not prove a single cause of low extraction quality.

## Dataset and annotations

Use the original MC-OCR labeled training CSV. Audit finds 1155 source rows; exclude all conflicting identical-image annotations, identical labeled duplicates, and unlabeled rows. Retain 1091 images in 150 conservative groups. Seed 42 assigns whole groups to 764 train / 327 test (70.03% / 29.97%). Group identity uses seller, address, SHA256 and near-image dHash. Grouping is conservative; contributor independence cannot be proved from this dataset.

Do not reuse the V3 train/test membership. Test membership changes, so V3 and V4 scores are not a controlled comparison. Do not load the V3 adapter: always initialize a new LoRA adapter from the pinned pretrained 2B revision.

Normalize only Unicode NFC and intra-line whitespace; preserve line breaks, spelling, currency, amount separators and source annotation order. Keep `raw_fields` alongside normalized fields. Join repeated labels with newline in their annotated order; do not guess a new monetary value or silently discard contact details from addresses.

The source audit includes 975 multiline TOTAL_COST annotations, 486 multiline SELLER_ADDRESS annotations and 178 amount strings the conservative numeric parser cannot resolve. These counts include subsequently excluded annotated rows. TOTAL_COST often contains both its label and amount (e.g. `Tổng tiền:\n74,000`); address blocks can include telephone/contact lines. V4 prompt states this annotation convention explicitly. Flags are diagnostics, not an automatic relabeling decision. No exhaustive human visual correction has been performed.

All V4 train target JSONs fit 512 tokens using the official 2B tokenizer; maximum measured target length is 242. This check uses only the new training set. Test labels are used solely for descriptive annotation auditing and final scoring, not hyperparameter selection.

## Input and memory

`input_v4.prepare_input` serves both the training collator and inference. It emits `[id](x1,y1,x2,y2) text`, with clipped integer boxes in 0–1000. Confidence remains in the complete OCR document/evidence, not the VLM prompt. Keep all OCR if it fits. Otherwise choose lines by fixed header/footer position and Vietnamese/English address/payment/time keywords, including neighbours; preserve original order among selected lines. Selection never receives target fields. Save selected/omitted IDs in prediction model metadata. Keep full OCR evidence in predictions.

Use the same 4096-token context and 512-token answer reservation in both paths. No token-level truncation is enabled. Always retain complete visual tokens and target JSON; the collator rejects impossible examples rather than silently dropping them. The image supplied to the processor is the same cached cropped/deskewed/oriented image.

Request max_pixels=524288. A training-only memory gate audits all training inputs and performs forward/backward on the four longest fitted inputs on each T4. Verify LoRA-only trainability, finite loss and finite nonzero gradients. No optimizer step occurs in this gate, and RNG is restored. If either rank OOMs, both ranks retry at the fixed 262144 fallback. The effective resolution is saved and used identically for inference. Failure at fallback stops the job before full training. These probes reduce risk; they cannot prove every future batch will fit.

During greedy generation pass `logits_to_keep=1` explicitly to avoid computing vocabulary logits for all prompt positions through PEFT. This is independent of context selection. Use one beam and a maximum 512 output tokens. Keep the existing FP16/SDPA stack and isolated Paddle GPU environment.

## Training

Pinned Qwen/Qwen3-VL-2B-Instruct revision `89644892e4d85e24eaac8bacfd4f463576704203`. New LoRA rank 16, alpha 32, dropout 0.05 on language attention q/k/v/o only. Freeze vision encoder and all base parameters. Assistant-only loss; answer-only logits include the preceding token for causal shifting.

One epoch; two T4 DDP ranks; FP16; microbatch 1/rank; accumulation 4; effective batch 8. AdamW, learning rate 1e-4, cosine scheduler, warmup 0.05, max gradient norm 1.0, SDPA and nonreentrant gradient checkpointing. No validation, best-checkpoint selection, NF4 or resume from V3.

## Cache and launch

The OCR stage was subsequently changed by request to Paddle detection + VieSVTR v7 ONNX recognition. The previous V3-cache reuse instruction is superseded: rebuild a fresh cache for all images and follow [VieSVTR integration, leakage audit and OCR-only launch](viesvtr.md). Keep all Qwen/LoRA settings above unchanged.

```bash
python scripts/build_kaggle_kernel.py \
  --output artifacts/kaggle/kernel-train-2b-v4 \
  --script scripts/kaggle_train.py --config configs/kaggle_train_2b_v4.json \
  --slug vietnamese-receipt-qwen3-vl-2b-lora-v4 \
  --title 'Vietnamese Receipt Qwen3 VL 2B LoRA V4' \
  --baseline-output /kaggle/working/train_2b_v4_viesvtr --gpu-ocr
kaggle kernels push -p artifacts/kaggle/kernel-train-2b-v4 --accelerator NvidiaTeslaT4 -t 21600
```

## Evaluation and artifacts

Run all 327 test images after training. Save ground truth, predictions with full OCR/confidence/evidence, raw output, selected/omitted OCR IDs, error details and focused address/total errors. Invalid JSON and inference/OOM failures remain in denominators. OOM clears unused CUDA cache and evaluation continues without dropping or retry-scoring a record. Latency includes failed-call durations. The model is preloaded; no test warmup is excluded from the V4 measured calls. OCR is warm-cache and reported separately.

Report per-field EM/CER, macro field EM, document EM, micro CER, JSON validity, mean/p50/p95 latency, inference failure rate, training/evaluation CUDA peak allocated/reserved memory, OCR/cache restore/training/evaluation wall times. CUDA allocator peaks are not whole-device physical-memory peaks. Error categories based on OCR evidence are heuristics, not proven causal diagnoses.

Do not report V4 quality before the GPU job finishes. Local tiny-model tests verify wiring, not pretrained quality or T4 capacity.

Kaggle accepted notebook version 4 and renamed its slug to `lhgbao/vietnamese-receipt-qwen3-vl-2b-lora-v4` to match the title. Historical version 3 remains under that notebook identity; later rebuilds pin that version for OCR reuse. At submission the runtime was RUNNING and installing dependencies; no V4 quality or GPU-capacity result is claimed here.
