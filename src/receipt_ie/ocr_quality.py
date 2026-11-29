"""Training-only OCR audit: detected-page evidence plus annotated-line recognition CER."""

import argparse
import ast
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import CATEGORIES, LABELS
from .evaluation import edit_distance, metric_text
from .io import read_jsonl, write_json, write_jsonl
from .schema import FIELDS, OCRDocument
from .validation import ground
from .viesvtr_ocr import BENCHMARK_INTEGRITY, recognizer_for


def sample_train(rows, count, seed=42):
    if not rows or count < 1:
        raise ValueError("OCR quality requires nonempty training samples")
    return sorted(
        random.Random(seed).sample(rows, min(count, len(rows))), key=lambda row: row["id"]
    )


def evaluate_quality(train, output, samples=12):
    from paddleocr import TextLineOrientationClassification
    from paddlex.inference.pipelines.components.common.crop_image_regions import CropByPolys

    rows = read_jsonl(train)
    chosen = sample_train(rows, samples)
    output.mkdir(parents=True, exist_ok=False)
    sources = {}
    for path in {row["source_csv"] for row in chosen}:
        with open(path, encoding="utf-8-sig", newline="") as stream:
            sources.update({row["img_id"]: row for row in csv.DictReader(stream)})
    rec, cropper = recognizer_for("cpu"), CropByPolys(det_box_type="quad")
    orientation = TextLineOrientationClassification(
        model_name="PP-LCNet_x1_0_textline_ori", device="cpu"
    )
    line_details, documents = [], []
    exact = distance = characters = 0
    failed = unaligned = 0
    start = time.perf_counter()
    for row in chosen:
        document = OCRDocument.model_validate(row["ocr"])
        page = Image.open(document.processed_image).convert("RGB")
        draw = ImageDraw.Draw(page)
        for line in document.lines:
            draw.polygon(line.polygon, outline="red", width=2)
            draw.text(line.polygon[0], str(line.id), fill="blue")
        overlay = output / f"{row['id']}.png"
        page.thumbnail((900, 1800))
        page.save(overlay)
        documents.append(
            {
                "id": row["id"],
                "split": "train",
                "fields": row["fields"],
                "ocr": document.model_dump(),
                "overlay": str(overlay),
                "field_evidence": {
                    field: ground(row["fields"][field], document, field).model_dump()
                    for field in FIELDS
                },
            }
        )
        original = sources[row["id"]]
        texts, labels = original["anno_texts"].split("|||"), original["anno_labels"].split("|||")
        polygons = ast.literal_eval(original["anno_polygons"])
        if not (len(texts) == len(labels) == len(polygons)):
            unaligned += 1
            continue
        image = np.asarray(Image.open(row["image"]).convert("RGB"))[:, :, ::-1].copy()
        for index, (text, label, polygon) in enumerate(zip(texts, labels, polygons, strict=True)):
            if LABELS[label.strip().upper()] != CATEGORIES[int(polygon["category_id"])]:
                unaligned += 1
                continue
            reference = metric_text(text)
            error, prediction, confidence = None, "", None
            try:
                points = np.concatenate(
                    [np.asarray(segment).reshape(-1, 2) for segment in polygon["segmentation"]]
                )
                crop = cropper(image, [points])[0]
                direction = int(orientation.predict(crop)[0]["class_ids"][0])
                if direction == 1:
                    crop = np.rot90(crop, 2).copy()
                prediction, confidence = rec(crop[:, :, ::-1].copy())
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                failed += 1
            prediction = metric_text(prediction)
            exact += reference == prediction and error is None
            distance += edit_distance(reference, prediction)
            characters += len(reference)
            line_details.append(
                {
                    "id": row["id"],
                    "annotation_line": index,
                    "field": LABELS[label.strip().upper()],
                    "reference": reference,
                    "prediction": prediction,
                    "confidence": confidence,
                    "error": error,
                }
            )
    if not line_details or not characters or not any(doc["ocr"]["lines"] for doc in documents):
        raise RuntimeError(
            "OCR sanity check has no scorable lines or detected text; do not fine-tune VLM"
        )
    summary = {
        "split": "train",
        "seed": 42,
        "documents": len(chosen),
        "sample_ids": [row["id"] for row in chosen],
        "annotated_line_crops": len(line_details),
        "recognition_cer_micro": distance / characters,
        "recognition_line_exact_match": exact / len(line_details),
        "recognition_crop_failures": failed,
        "unaligned_annotation_records": unaligned,
        "detected_lines": sum(len(doc["ocr"]["lines"]) for doc in documents),
        "field_exact_evidence_rate": {
            field: sum(
                doc["field_evidence"][field]["match"] == "exact"
                for doc in documents
                if doc["fields"][field]
            )
            / max(1, sum(bool(doc["fields"][field]) for doc in documents))
            for field in FIELDS
        },
        "seconds": time.perf_counter() - start,
        "benchmark_integrity": BENCHMARK_INTEGRITY,
        "definitions": {
            "recognition_cer": "Official VieSVTR on rectified, orientation-corrected annotated original-image crops; not detector end-to-end CER. Failed crops remain in CER denominator.",
            "field_evidence": "Heuristic exact evidence coverage in full detector+recognizer output; no VLM predictions.",
            "selection": "Fixed seed from training manifest only; no test set selection or threshold tuning.",
            "quality_gate": "Sanity checks only; no accuracy threshold or claim of clean generalization.",
        },
    }
    write_jsonl(output / "sample_documents.jsonl", documents)
    write_jsonl(output / "annotated_line_predictions.jsonl", line_details)
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    print(
        json.dumps(evaluate_quality(args.train, args.output, args.samples), ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
