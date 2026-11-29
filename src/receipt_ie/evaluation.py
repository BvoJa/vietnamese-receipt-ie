"""Ground-truth evaluation with explicit metric definitions and failure accounting."""

import json
import logging
import statistics
import time
import unicodedata
from collections import Counter
from pathlib import Path

from .io import read_jsonl, write_json, write_jsonl
from .schema import FIELDS, OCRDocument, ReceiptFields
from .validation import ground, parse_output

logger = logging.getLogger(__name__)


def assert_held_out(rows: list[dict], adapter: str | None):
    if adapter is None:
        return
    from .data import assert_disjoint

    metadata = json.loads((Path(adapter) / "training_metadata.json").read_text())
    membership = metadata["split_membership"]
    if membership["validation"]:
        assert_disjoint(membership["train"], membership["validation"], rows)
    else:
        assert_disjoint(membership["train"], rows)


def metric_text(value: str | None) -> str:
    return " ".join(unicodedata.normalize("NFC", value or "").split())


def edit_distance(reference: str, prediction: str) -> int:
    previous = list(range(len(prediction) + 1))
    for i, left in enumerate(reference, start=1):
        current = [i]
        for j, right in enumerate(prediction, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def latency_summary(values):
    ordered = sorted(values)
    return {
        "measured_documents": len(values),
        "mean": statistics.mean(values) if values else None,
        "p50": statistics.median(values) if values else None,
        "p95": ordered[min(len(ordered) - 1, int((len(ordered) - 1) * 0.95 + 0.5))]
        if ordered
        else None,
    }


def score_predictions(truth: list[dict], predictions: list[dict]) -> tuple[dict, list[dict]]:
    if not truth:
        raise ValueError("Cannot evaluate an empty test set")
    by_id = {row["id"]: row for row in predictions}
    if len(by_id) != len(predictions) or len({r["id"] for r in truth}) != len(truth):
        raise ValueError("Duplicate evaluation IDs")
    if set(by_id) != {row["id"] for row in truth}:
        raise ValueError(
            "Prediction IDs must match ground truth exactly, including failed documents"
        )
    correct, distances, characters, error_counts = Counter(), Counter(), Counter(), Counter()
    valid_json = document_matches = 0
    latencies = []
    details = []
    for row in truth:
        target = ReceiptFields.model_validate(row["fields"]).model_dump()
        prediction = by_id[row["id"]]
        fields, parse_errors = parse_output(prediction.get("raw_output", ""))
        valid_json += fields is not None
        values = fields.model_dump() if fields else dict.fromkeys(FIELDS)
        document_correct = fields is not None
        document_errors = []
        ocr = OCRDocument.model_validate(prediction["ocr"]) if prediction.get("ocr") else None
        if parse_errors:
            error_counts["invalid_json_or_inference_failure"] += 1
        for field in FIELDS:
            reference, predicted = metric_text(target[field]), metric_text(values[field])
            matched = fields is not None and reference == predicted
            correct[field] += matched
            document_correct = document_correct and matched
            distances[field] += edit_distance(reference, predicted)
            characters[field] += len(reference)
            if not matched:
                category = "unattributed_no_ocr"
                if ocr:
                    evidence = ground(target[field], ocr, field)
                    category = (
                        "extraction_error_with_ocr_evidence"
                        if evidence.match == "exact"
                        else "ocr_evidence_gap_possible_ocr_error"
                    )
                error_counts[category] += 1
                document_errors.append(
                    {
                        "field": field,
                        "reference": target[field],
                        "prediction": values[field],
                        "category": category,
                    }
                )
            elif prediction.get("evidence", {}).get(field, {}).get("needs_review"):
                error_counts["validation_review_on_correct_field"] += 1
        document_matches += document_correct
        latency = prediction.get("latency_ms", {}).get("total")
        if isinstance(latency, (int, float)) and latency >= 0:
            latencies.append(float(latency))
        details.append(
            {
                "id": row["id"],
                "document_exact_match": bool(document_correct),
                "errors": document_errors,
                "parse_errors": parse_errors,
                "inference_error": prediction.get("inference_error"),
            }
        )
    count = len(truth)
    report = {
        "documents": count,
        "field_exact_match": {f: correct[f] / count for f in FIELDS},
        "field_exact_match_macro": sum(correct.values()) / (count * len(FIELDS)),
        "document_exact_match": document_matches / count,
        "json_validity": valid_json / count,
        "inference_failure_rate": sum("inference_error" in p for p in predictions) / count,
        "field_cer": {f: distances[f] / characters[f] if characters[f] else None for f in FIELDS},
        "cer_micro": sum(distances.values()) / sum(characters.values())
        if sum(characters.values())
        else None,
        "latency_ms": latency_summary(latencies),
        "stage_latency_ms": {
            stage: latency_summary(
                [
                    float(prediction["latency_ms"][stage])
                    for prediction in predictions
                    if isinstance(prediction.get("latency_ms", {}).get(stage), (float, int))
                    and prediction["latency_ms"][stage] >= 0
                ]
            )
            for stage in ("ocr", "vlm", "validation")
        },
        "error_counts": dict(error_counts),
        "definitions": {
            "exact_match": "NFC + whitespace folding, case sensitive; no money/date normalization",
            "cer": "Levenshtein / ground-truth characters on four extracted fields; not full-page OCR CER",
            "null": "Missing annotation is null; invalid JSON fails every field including null targets",
            "latency": "Only measured calls; cold starts and cache policy must be reported separately",
            "attribution": "OCR-evidence heuristics, not proven causal labels",
        },
    }
    return report, details


def evaluate(manifest: Path, pipeline, output: Path, warmup: bool = True) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Evaluation output must be empty to prevent stale or overwritten metrics")
    rows = read_jsonl(manifest)
    if not rows:
        raise ValueError("Empty test manifest")
    predictions = []
    assert_held_out(rows, getattr(pipeline.extractor, "adapter", None))
    if warmup:
        pipeline.extract(rows[0]["image"])
    from .io import sha256

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "ground_truth.jsonl", rows)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for index, row in enumerate(rows, start=1):
            if sha256(row["image"]) != row["image_sha256"]:
                raise ValueError(f"Test image changed since splitting: {row['id']}")
            start = time.perf_counter()
            try:
                prediction = pipeline.extract(row["image"]).model_dump(mode="json")
            except Exception as error:
                prediction = {
                    "raw_output": "",
                    "inference_error": f"{type(error).__name__}: {error}",
                    "latency_ms": {"total": (time.perf_counter() - start) * 1000},
                }
                prediction.update(getattr(error, "receipt_context", {}))
                if type(error).__name__ == "OutOfMemoryError":
                    import torch

                    torch.cuda.empty_cache()
                if "ocr" not in prediction and hasattr(pipeline, "ocr"):
                    try:
                        prediction["ocr"] = pipeline.ocr.run(row["image"]).model_dump(mode="json")
                    except Exception as ocr_error:
                        prediction["ocr_error"] = str(ocr_error)
            predictions.append({"id": row["id"], "ground_truth": row["fields"], **prediction})
            stream.write(json.dumps(predictions[-1], ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            logger.info(
                "Evaluated %s/%s receipts; inference_error=%s",
                index,
                len(rows),
                "inference_error" in prediction,
            )
    report, details = score_predictions(rows, predictions)
    write_jsonl(output / "errors.jsonl", details)
    write_jsonl(
        output / "address_total_errors.jsonl",
        [
            {
                **item,
                "errors": [
                    error
                    for error in item["errors"]
                    if error["field"] in ("SELLER_ADDRESS", "TOTAL_COST")
                ],
            }
            for item in details
            if any(error["field"] in ("SELLER_ADDRESS", "TOTAL_COST") for error in item["errors"])
        ],
    )
    if all("inference_error" in prediction for prediction in predictions):
        raise RuntimeError("All inference calls failed; diagnostics saved, no metrics produced")
    report.update(
        {
            "test_manifest_sha256": sha256(manifest),
            "warmup": warmup,
            "model": pipeline.extractor.metadata(),
            "ocr_cache_policy": "content-addressed; warm cache allowed, includes cache hit timings",
        }
    )
    write_json(output / "metrics.json", report)
    return report
