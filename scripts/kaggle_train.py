"""Prepare OCR-cached splits, fine-tune Qwen3-VL with FP16 LoRA across 2 GPUs, and evaluate."""

import argparse
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from kaggle_baseline import curate_rows, find_training_data

from receipt_ie.annotation_audit import audit_annotations
from receipt_ie.data import assert_disjoint, prepare
from receipt_ie.evaluation import evaluate
from receipt_ie.io import read_jsonl, sha256, write_json, write_jsonl
from receipt_ie.ocr_batch import CachedOCREngine
from receipt_ie.pipeline import ReceiptPipeline
from receipt_ie.vlm import QwenExtractor


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/train_2b"))
    parser.add_argument("--config", type=Path, default=Path("configs/kaggle_train_2b.json"))
    parser.add_argument(
        "--ocr-only",
        action="store_true",
        help="Rebuild OCR cache and inspect train quality before VLM",
    )
    parser.add_argument("--smoke", action="store_true", help="Small real two-GPU OCR and DDP gate")
    parser.add_argument(
        "--ocr-cache", type=Path, help="Reusable GPU OCR cache outside this run's output"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = json.loads(args.config.read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle training requires CUDA GPUs")
    if torch.cuda.device_count() != 2:
        raise RuntimeError("This configuration requires exactly two visible T4 GPUs")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a fresh output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "run_config.json", config)

    csv_path, images = find_training_data(args.input)
    logging.info("Original annotation CSV: %s", csv_path)
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        original_rows = list(reader)
    eligible, excluded = curate_rows(original_rows, images)
    labeled_csv = args.output / "labeled_source.csv"
    with labeled_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(eligible)

    audit_annotations(original_rows, excluded, args.output / "data_audit")
    splits = prepare(
        [labeled_csv],
        images,
        args.output / "splits",
        seed=config["seed"],
        val_ratio=0 if config.get("input_version") == "v4" else 0.15,
        test_ratio=0.3 if config.get("input_version") == "v4" else 0.15,
        normalize_truth=config.get("input_version") == "v4",
    )
    train_rows, validation_rows, test_rows = [
        read_jsonl(args.output / "splits" / f"{name}.jsonl")
        if (args.output / "splits" / f"{name}.jsonl").exists()
        else []
        for name in ("train", "validation", "test")
    ]
    if validation_rows:
        assert_disjoint(train_rows, validation_rows, test_rows)
    else:
        assert_disjoint(train_rows, test_rows)
    if config.get("train_test_only", False) and validation_rows:
        train_rows += validation_rows
        validation_rows = []
        write_jsonl(args.output / "splits/train.jsonl", train_rows)
        (args.output / "splits/validation.jsonl").unlink()
        splits["counts"] = {"train": len(train_rows), "test": len(test_rows)}
        write_json(args.output / "splits/report.json", splits)
        assert_disjoint(train_rows, test_rows)
    logging.info("Locked split counts: %s", splits["counts"])
    if args.smoke:
        for name, rows in zip(
            ("train", "validation", "test"), (train_rows, validation_rows, test_rows), strict=True
        ):
            if rows:
                write_jsonl(args.output / "splits" / f"{name}.jsonl", rows[:4])

    cache_restore_start = time.perf_counter()
    if config.get("reuse_v3_cache", False):
        candidates = sorted(args.input.rglob("train_2b/ocr_cache"))
        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected mounted V3 OCR cache, found {len(candidates)}; attach V3 output"
            )
        shutil.copytree(candidates[0], args.output / "ocr_cache", dirs_exist_ok=True)
        logging.info("Copied V3 OCR cache: %s", candidates[0])
    cache_restore_seconds = time.perf_counter() - cache_restore_start
    ocr_start = time.perf_counter()
    train_ocr = args.output / "splits/train_ocr.jsonl"
    val_ocr = args.output / "splits/validation_ocr.jsonl"
    ocr_python = os.environ.get("RECEIPT_OCR_PYTHON", "/tmp/receipt-paddle-venv/bin/python")
    ocr_env = os.environ.copy()
    # Keep CUDA 12.6 libraries confined to the Paddle/ORT child, never torchrun.
    gpu_site = Path(ocr_python).parent.parent / "lib/python3.11/site-packages"
    libraries = sorted(gpu_site.glob("nvidia/*/lib"))
    ocr_env["LD_LIBRARY_PATH"] = (
        ":".join(map(str, libraries)) + ":" + ocr_env.get("LD_LIBRARY_PATH", "")
    )
    subprocess.run(
        [
            ocr_python,
            "-m",
            "receipt_ie.ocr_batch",
            "--splits",
            str(args.output / "splits"),
            "--cache",
            str(
                args.ocr_cache or Path(config.get("ocr_cache_dir", str(args.output / "ocr_cache")))
            ),
            "--batch-size",
            str(config.get("ocr_batch_size", 8)),
            "--backend",
            config.get("ocr_backend", "paddle"),
        ],
        check=True,
        env=ocr_env,
    )
    ocr_seconds = time.perf_counter() - ocr_start
    logging.info("OCR caching complete in %.1fs", ocr_seconds)

    if config.get("ocr_backend") == "viesvtr":
        subprocess.run(
            [
                ocr_python,
                "-m",
                "receipt_ie.ocr_quality",
                "--train",
                str(train_ocr),
                "--output",
                str(args.output / "ocr_quality"),
                "--samples",
                "12",
            ],
            check=True,
            env=ocr_env,
        )
        if args.ocr_only:
            logging.info("OCR_ONLY_COMPLETE; inspect train quality before VLM training")
            return
    gpu_count = torch.cuda.device_count()
    logging.info(
        "Launching DDP LoRA training on %d GPU(s) (quantize=%s)",
        gpu_count,
        config.get("quantize", False),
    )
    train_out = args.output / "train_run"
    train_start = time.perf_counter()
    torchrun = str(Path(sys.executable).with_name("torchrun"))
    subprocess.run(
        [
            torchrun,
            "--standalone",
            f"--nproc_per_node={gpu_count}",
            "-m",
            "receipt_ie.training",
            "--train",
            str(train_ocr),
            "--output",
            str(train_out),
            "--config",
            str(args.config),
        ]
        + (["--validation", str(val_ocr)] if validation_rows else [])
        + (["--max-steps", "2"] if args.smoke else []),
        check=True,
    )
    train_seconds = time.perf_counter() - train_start
    logging.info("Training complete in %.1fs", train_seconds)
    if args.smoke:
        write_json(
            args.output / "smoke_passed.json",
            {
                "gpu_count": gpu_count,
                "ocr_seconds": ocr_seconds,
                "training_seconds": train_seconds,
                "ddp_steps": 2,
            },
        )
        return

    adapter_dir = train_out / "adapter"
    effective = json.loads((adapter_dir / "training_metadata.json").read_text())
    config = effective["config"]
    write_json(args.output / "effective_config.json", config)
    extractor = QwenExtractor(
        adapter=str(adapter_dir),
        model_id=config["model_id"],
        revision=config["revision"],
        quantize=config.get("quantize", False),
        max_pixels=config["max_pixels"],
        max_context=config.get("eval_max_context", 8192),
        input_version=config.get("input_version", "v1"),
        max_new_tokens=config["max_new_tokens"],
    )
    engine = CachedOCREngine(read_jsonl(args.output / "splits/test_ocr.jsonl"))
    pipeline = ReceiptPipeline(engine, extractor)
    extractor._load()
    for device in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(device)
    eval_start = time.perf_counter()
    report = evaluate(
        args.output / "splits/test.jsonl",
        pipeline,
        args.output / "evaluation",
        warmup=config.get("input_version") != "v4",
    )
    predictions = read_jsonl(args.output / "evaluation/predictions.jsonl")
    successes = [p for p in predictions if "inference_error" not in p]
    report.update(
        {
            "model_name": config["model_id"].split("/")[-1],
            "fine_tuned": True,
            "quantize": config.get("quantize", False),
            "gpus_used_for_training": gpu_count,
            "split_counts": splits["counts"],
            "source_csv_sha256": sha256(csv_path),
            "ocr_cache_seconds": ocr_seconds,
            "cache_restore_seconds": cache_restore_seconds,
            "ocr_gpu_timing": json.loads((args.output / "splits/ocr_timing.json").read_text()),
            "ocr_cache_policy": "GPU OCR precomputed for all splits; evaluation latency includes cache lookup, not cold OCR",
            "training_wall_seconds": train_seconds,
            "training_gpu_memory": effective.get("gpu_memory"),
            "effective_config": config,
            "benchmark_integrity": (
                __import__(
                    "receipt_ie.viesvtr_ocr", fromlist=["BENCHMARK_INTEGRITY"]
                ).BENCHMARK_INTEGRITY
                if config.get("ocr_backend") == "viesvtr"
                else {"clean_recognizer_pretraining": "not audited"}
            ),
            "evaluation_wall_seconds": time.perf_counter() - eval_start,
            "successful_inferences": len(successes),
            "failed_inferences": len(test_rows) - len(successes),
            "inference_failure_rate": (len(test_rows) - len(successes)) / len(test_rows),
            "peak_gpu_memory_MiB": {
                str(i): {
                    "allocated": torch.cuda.max_memory_allocated(i) / 2**20,
                    "reserved": torch.cuda.max_memory_reserved(i) / 2**20,
                }
                for i in range(torch.cuda.device_count())
            },
        }
    )
    write_json(args.output / "evaluation/metrics.json", report)
    logging.info("TRAINING_COMPLETE %s", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
