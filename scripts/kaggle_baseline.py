"""Run the unchanged receipt pipeline as an unfine-tuned Qwen3-VL-4B baseline."""

import argparse
import csv
import importlib.metadata
import json
import logging
import platform
import time
from pathlib import Path

from receipt_ie.data import assert_disjoint, parse_annotation, prepare
from receipt_ie.evaluation import evaluate
from receipt_ie.io import read_jsonl, sha256, write_json
from receipt_ie.ocr import PaddleOCREngine
from receipt_ie.pipeline import ReceiptPipeline
from receipt_ie.vlm import QwenExtractor


def find_training_data(root: Path) -> tuple[Path, Path]:
    csvs = sorted(root.rglob("mcocr_train_df.csv"))
    if len(csvs) != 1:
        raise ValueError(f"Expected exactly one original training CSV, found {len(csvs)}")
    csv_path = csvs[0]
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"img_id", "anno_texts", "anno_labels"} <= set(reader.fieldnames or []):
            raise ValueError("Selected CSV lacks ground truth")
        first_id = next(reader)["img_id"]
    matches = sorted(csv_path.parent.rglob(first_id))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one original training image for {first_id}, found {len(matches)}"
        )
    return csv_path, matches[0].parent


def curate_rows(rows: list[dict], images: Path) -> tuple[list[dict], list[dict]]:
    """Exclude ambiguous GT and deduplicate before any split or model inference."""
    by_hash = {}
    excluded = []
    root = images.resolve()
    for row in rows:
        if not row["anno_labels"] and not row["anno_texts"]:
            excluded.append({"id": row["img_id"], "reason": "No field labels or transcriptions"})
            continue
        path = (root / row["img_id"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Source image missing or outside image root: {row['img_id']}")
        digest = sha256(path)
        fields = parse_annotation(row)["fields"]
        by_hash.setdefault(digest, []).append((row, fields))
    eligible = []
    for digest, group in sorted(by_hash.items()):
        group.sort(key=lambda item: item[0]["img_id"])
        if any(fields != group[0][1] for _, fields in group):
            excluded.extend(
                {
                    "id": row["img_id"],
                    "image_sha256": digest,
                    "reason": "Identical image has conflicting ground truth; exclude entire hash group",
                }
                for row, _ in group
            )
        else:
            eligible.append(group[0][0])
            excluded.extend(
                {
                    "id": row["img_id"],
                    "image_sha256": digest,
                    "reason": "Duplicate image with identical fields",
                    "retained_id": group[0][0]["img_id"],
                }
                for row, _ in group[1:]
            )
    return sorted(eligible, key=lambda row: row["img_id"]), sorted(
        excluded, key=lambda row: row["id"]
    )


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/baseline_4b"))
    parser.add_argument("--config", type=Path, default=Path("configs/kaggle_baseline_4b.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = json.loads(args.config.read_text())
    if config["adapter"] is not None:
        raise ValueError("This baseline must not load an adapter")
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle baseline requires a CUDA GPU")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a fresh output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "run_config.json", config)
    torch.manual_seed(config["seed"])
    environment = {
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "paddleocr",
                "paddlepaddle",
                "paddlex",
                "torch",
                "torchvision",
                "transformers",
                "peft",
                "accelerate",
                "bitsandbytes",
                "pydantic",
                "numpy",
            )
        },
        "gpus": [
            {
                "name": torch.cuda.get_device_name(i),
                "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory,
            }
            for i in range(torch.cuda.device_count())
        ],
        "inference_device": "cuda:0",
        "training_performed": False,
    }
    write_json(args.output / "environment.json", environment)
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
    write_json(
        args.output / "data_audit.json",
        {
            "source_csv": str(csv_path),
            "source_csv_sha256": sha256(csv_path),
            "original_records": len(original_rows),
            "eligible_records": len(eligible),
            "excluded": excluded,
            "label_aliases": {"TOTAL_TOTAL_COST": "TOTAL_COST"},
        },
    )
    splits = prepare([labeled_csv], images, args.output / "splits", seed=config["seed"])
    train_rows, validation, test = [
        read_jsonl(args.output / "splits" / f"{name}.jsonl")
        for name in ("train", "validation", "test")
    ]
    assert_disjoint(train_rows, validation, test)
    logging.info("Locked split counts: %s", splits["counts"])
    engine = PaddleOCREngine(args.output / "ocr_cache", device="cpu")
    extractor = QwenExtractor(
        **{
            key: config[key]
            for key in (
                "model_id",
                "revision",
                "adapter",
                "quantize",
                "max_pixels",
                "max_context",
                "max_new_tokens",
            )
        }
    )
    pipeline = ReceiptPipeline(engine, extractor)
    start = time.perf_counter()
    # Warm models on a validation image; every distinct test image starts with a cold OCR cache.
    logging.info("Loading models and warming up on one validation image")
    pipeline.extract(validation[0]["image"])
    warmup_seconds = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    inference_start = time.perf_counter()
    report = evaluate(
        args.output / "splits/test.jsonl", pipeline, args.output / "evaluation", warmup=False
    )
    predictions = read_jsonl(args.output / "evaluation/predictions.jsonl")
    successes = [p for p in predictions if "inference_error" not in p]
    model_name = config["model_id"].split("/")[-1]
    report.update(
        {
            "baseline": f"{model_name} pretrained, no fine-tuning, "
            + ("NF4 4-bit" if config["quantize"] else "FP16 without quantization"),
            "split_counts": splits["counts"],
            "split_groups": splits["groups"],
            "dataset": config["dataset"],
            "source_csv_sha256": sha256(csv_path),
            "successful_inferences": len(successes),
            "failed_inferences": len(test) - len(successes),
            "external_warmup": {
                "split": "validation",
                "documents": 1,
                "seconds_including_model_load": warmup_seconds,
            },
            "evaluation_wall_seconds": time.perf_counter() - inference_start,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "needs_review_rate": sum(p["needs_review"] for p in successes) / len(successes),
            "mean_stage_latency_ms": {
                stage: sum(p["latency_ms"][stage] for p in successes) / len(successes)
                for stage in ("ocr", "vlm", "validation", "total")
            },
            "ocr_cache_policy": "Fresh run directory; validation-only warmup; identical source hashes may reuse OCR",
            "limitations": [
                "Unfine-tuned baseline, not a trained receipt model",
                "MC-OCR labeled-train holdout, not competition private test",
                "Pretraining exposure to public MC-OCR cannot be ruled out",
                "Strict raw field EM, no semantic/date/money correction",
            ],
        }
    )
    write_json(args.output / "evaluation/metrics.json", report)
    logging.info("BASELINE_COMPLETE %s", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
