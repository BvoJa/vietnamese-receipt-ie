"""Annotation diagnostics; never infer or replace a monetary label."""

from collections import Counter

from .data import normalize_ground_truth, parse_annotation
from .io import write_json, write_jsonl
from .validation import normalize_amount


def audit_annotations(rows, excluded, output):
    details, counts = [], Counter()
    for row in rows:
        if not row.get("anno_labels"):
            continue
        raw = parse_annotation(row)["fields"]
        clean = normalize_ground_truth(raw)
        flags = []
        for field in ("SELLER_ADDRESS", "TOTAL_COST"):
            value = clean[field]
            if value and "\n" in value:
                flags.append(f"multiline_{field}")
            if raw[field] != value:
                flags.append(f"whitespace_or_NFC_{field}")
        if clean["TOTAL_COST"] and normalize_amount(clean["TOTAL_COST"]) is None:
            flags.append("unparsed_TOTAL_COST")
        counts.update(flags)
        details.append(
            {
                "id": row["img_id"],
                "raw_fields": raw,
                "fields": clean,
                "flags": flags,
                "normalized_amount_diagnostic": normalize_amount(clean["TOTAL_COST"]),
            }
        )
    write_jsonl(output / "annotation_audit.jsonl", details)
    write_jsonl(output / "excluded.jsonl", excluded)
    write_json(
        output / "annotation_summary.json",
        {
            "annotated_records": len(details),
            "excluded_records": len(excluded),
            "flags": dict(counts),
            "policy": "Preserve source label order, join same-field lines with newline; NFC/whitespace only. Never choose another total or reorder address from test examples.",
        },
    )
