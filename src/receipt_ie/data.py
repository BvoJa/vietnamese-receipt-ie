"""Parse MC-OCR CSVs and create reproducible, group-disjoint labeled splits."""

import ast
import csv
import hashlib
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .io import sha256, write_json, write_jsonl
from .schema import FIELDS, ReceiptFields

LABELS = {
    "SELLER": "SELLER",
    "ADDRESS": "SELLER_ADDRESS",
    "SELLER_ADDRESS": "SELLER_ADDRESS",
    "TIMESTAMPS": "TIMESTAMP",
    "TIMESTAMP": "TIMESTAMP",
    "TOTAL_COST": "TOTAL_COST",
    "TOTAL_TOTAL_COST": "TOTAL_COST",
}
CATEGORIES = {15: "SELLER", 16: "SELLER_ADDRESS", 17: "TIMESTAMP", 18: "TOTAL_COST"}


def canonical(text: str | None) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").casefold().split())


def parse_annotation(row: dict) -> dict:
    """anno_num counts receipt lines; it need not equal field or polygon count."""
    if "anno_labels" not in row or "anno_texts" not in row:
        raise ValueError("CSV has no labeled ground truth; submission templates cannot be scored")
    texts = row["anno_texts"].split("|||") if row["anno_texts"] else []
    labels = row["anno_labels"].split("|||") if row["anno_labels"] else []
    if len(texts) != len(labels) or not labels:
        raise ValueError("anno_texts and anno_labels must be nonempty and aligned")
    grouped = defaultdict(list)
    for label, text in zip(labels, texts, strict=True):
        label = label.strip().upper()
        if label not in LABELS:
            raise ValueError(f"Unknown annotation label: {label}")
        grouped[LABELS[label]].append(text.strip())
    fields = ReceiptFields(**{key: "\n".join(grouped[key]) or None for key in FIELDS})
    polygons = []
    if row.get("anno_polygons"):
        value = ast.literal_eval(row["anno_polygons"])
        if not isinstance(value, list):
            raise ValueError("anno_polygons must be a list")
        for item in value:
            category = int(item["category_id"])
            if category not in CATEGORIES:
                raise ValueError(f"Unknown polygon category: {category}")
            segments = item["segmentation"]
            if not isinstance(segments, list) or not segments:
                raise ValueError("Expected nonempty polygon segments")
            for coords in segments:
                if (
                    len(coords) < 6
                    or len(coords) % 2
                    or not all(isinstance(x, (float, int)) and math.isfinite(x) for x in coords)
                ):
                    raise ValueError("Polygon requires at least three finite coordinate pairs")
                polygons.append({"field": CATEGORIES[category], "coordinates": coords})
    return {"fields": fields.model_dump(), "polygons": polygons}


def normalize_ground_truth(fields: dict) -> dict:
    """NFC and whitespace only; retain transcription, currency and annotation line order."""
    return {
        key: (
            "\n".join(
                " ".join(unicodedata.normalize("NFC", line).split())
                for line in value.splitlines()
                if line.strip()
            )
            or None
        )
        if value is not None
        else None
        for key, value in fields.items()
    }


def difference_hash(path: Path) -> int:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("L").resize((9, 8))
        pixels = np.asarray(image)
    return int("".join("1" if bit else "0" for bit in (pixels[:, 1:] > pixels[:, :-1]).flat), 2)


def prepare(
    csv_paths: list[Path],
    images: Path,
    output: Path,
    seed: int = 42,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    normalize_truth: bool = False,
) -> dict:
    if not 0 <= val_ratio < 1 or not 0 < test_ratio < 1 or val_ratio + test_ratio >= 1:
        raise ValueError("Split ratios must be positive and sum to less than one")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty; preserve existing split membership")
    root = images.resolve()
    records = []
    ids = set()
    for csv_path in csv_paths:
        csv.field_size_limit(10_000_000)
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            for row_number, row in enumerate(csv.DictReader(stream), start=2):
                try:
                    image_id = row["img_id"].strip()
                    path = (root / image_id).resolve()
                    if not path.is_relative_to(root) or not path.is_file():
                        raise ValueError(f"Image missing or outside image root: {image_id}")
                    if image_id in ids:
                        raise ValueError(f"Repeated img_id: {image_id}")
                    annotation = parse_annotation(row)
                    if normalize_truth:
                        annotation["raw_fields"] = dict(annotation["fields"])
                        annotation["fields"] = normalize_ground_truth(annotation["fields"])
                    records.append(
                        {
                            "id": image_id,
                            "image": str(path),
                            "image_sha256": sha256(path),
                            "dhash": difference_hash(path),
                            "source_csv": str(csv_path.resolve()),
                            **annotation,
                        }
                    )
                    ids.add(image_id)
                except (ValueError, KeyError, TypeError, SyntaxError, OSError) as error:
                    raise ValueError(f"{csv_path}:{row_number}: {error}") from error
    if not records:
        raise ValueError("No labeled records")
    records.sort(key=lambda row: row["id"])

    parents = list(range(len(records)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(a, b):
        parents[find(a)] = find(b)

    seen = {}
    duplicates = {}
    for i, record in enumerate(records):
        fields = record["fields"]
        digest = record["image_sha256"]
        if digest in duplicates and duplicates[digest] != fields:
            raise ValueError("Identical image has conflicting annotations")
        duplicates[digest] = fields
        # Keep each seller together, including branches and repeated receipt photographs.
        keys = [("image", digest)]
        if fields["SELLER"]:
            keys.append(("seller", re.sub(r"\W", "", canonical(fields["SELLER"]))))
        if fields["SELLER_ADDRESS"]:
            keys.append(("address", re.sub(r"\W", "", canonical(fields["SELLER_ADDRESS"]))))
        for key in keys:
            if key in seen:
                union(i, seen[key])
            seen[key] = i
        for j in range(i):
            if (record["dhash"] ^ records[j]["dhash"]).bit_count() <= 4:
                union(i, j)
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[find(i)].append(record)
    if len(groups) < (3 if val_ratio else 2):
        raise ValueError("Need at least three independent groups for train/validation/test")
    grouped = list(groups.values())
    random.Random(seed).shuffle(grouped)
    grouped.sort(key=len, reverse=True)
    targets = {
        "train": len(records) * (1 - val_ratio - test_ratio),
        "validation": len(records) * val_ratio,
        "test": len(records) * test_ratio,
    }
    if not val_ratio:
        # Choose closest achievable 30% by whole groups; never break leakage groups.
        target = round(len(records) * test_ratio)
        reachable = {0: []}
        for index, group in enumerate(grouped):
            for size, chosen in list(reachable.items()):
                new_size = size + len(group)
                if new_size < len(records) and new_size not in reachable:
                    reachable[new_size] = chosen + [index]
        size = min((n for n in reachable if n), key=lambda n: (abs(n - target), n))
        test_groups = set(reachable[size])
        targets = {"train": len(records) - size, "test": size}
    splits = {name: [] for name in targets}
    for index, group in enumerate(grouped):
        name = (
            ("test" if index in test_groups else "train")
            if not val_ratio
            else max(targets, key=lambda key: (targets[key] - len(splits[key])) / targets[key])
        )
        group_id = hashlib.sha256("\n".join(sorted(x["id"] for x in group)).encode()).hexdigest()
        for record in group:
            record.pop("dhash")
            record["group"] = group_id
        splits[name].extend(group)
    if any(not rows for rows in splits.values()):
        raise ValueError(
            "Group sizes prevent nonempty splits; inspect grouping before changing ratios"
        )
    for name, rows in splits.items():
        write_jsonl(output / f"{name}.jsonl", sorted(rows, key=lambda row: row["id"]))
    report = {
        "seed": seed,
        "records": len(records),
        "groups": len(groups),
        "group_policy": "seller OR address OR sha256 OR dhash Hamming<=4; transitive",
        "counts": {k: len(v) for k, v in splits.items()},
        "requested_ratios": {
            "train": 1 - val_ratio - test_ratio,
            "validation": val_ratio,
            "test": test_ratio,
        },
        "normalized_ground_truth": normalize_truth,
        "field_presence": dict(Counter(k for r in records for k, v in r["fields"].items() if v)),
        "sources": {str(p): sha256(p) for p in csv_paths},
        "warning": "Approximate grouping is conservative, not proof of source/contributor independence",
    }
    write_json(output / "report.json", report)
    return report


def assert_disjoint(train: list[dict], validation: list[dict], test: list[dict] | None = None):
    """Fail before training if manifests overlap by any known identity."""
    splits = [train, validation] + ([test] if test is not None else [])
    if any(not split for split in splits):
        raise ValueError("Empty split")
    for key in ("id", "group", "image_sha256"):
        sets = [{row[key] for row in split} for split in splits]
        for i, left in enumerate(sets):
            if any(left & right for right in sets[i + 1 :]):
                raise ValueError(f"Data leakage detected by {key}")
