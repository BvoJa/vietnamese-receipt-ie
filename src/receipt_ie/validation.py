"""Strict JSON parsing, conservative Vietnamese normalization and OCR grounding."""

import json
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher

from pydantic import ValidationError

from .data import canonical
from .schema import FIELDS, FieldEvidence, OCRDocument, ReceiptFields


def normalize_amount(value: str | None) -> str | None:
    if not value or re.search(r"[-−]\s*\d", value):
        return None
    tokens = re.findall(r"\d+(?:[.,]\d+)*", value)
    if len(tokens) != 1:
        return None
    token = tokens[0]
    separators = set(token) & {".", ","}
    if len(separators) == 2:
        decimal = "." if token.rfind(".") > token.rfind(",") else ","
        grouped, fraction = token.rsplit(decimal, 1)
        thousands = "," if decimal == "." else "."
        if len(fraction) not in (1, 2) or not re.fullmatch(
            rf"\d{{1,3}}(?:{re.escape(thousands)}\d{{3}})+", grouped
        ):
            return None
        number = grouped.replace(thousands, "") + "." + fraction
    elif separators:
        sep = next(iter(separators))
        pieces = token.split(sep)
        if (
            len(pieces[-1]) == 3
            and 1 <= len(pieces[0]) <= 3
            and all(len(piece) == 3 for piece in pieces[1:])
        ):
            number = "".join(pieces)
        elif len(pieces) == 2 and len(pieces[-1]) in (1, 2):
            number = ".".join(pieces)
        else:
            return None
    else:
        number = token
    try:
        amount = Decimal(number)
    except InvalidOperation:
        return None
    if amount < 0 or amount > Decimal("1000000000000"):
        return None
    return (
        format(amount, "f").rstrip("0").rstrip(".") if "." in format(amount, "f") else str(amount)
    )


def normalize_timestamp(value: str | None) -> str | None:
    if not value:
        return None
    matches = re.findall(r"(?<!\d)(\d{1,4})[./-](\d{1,2})[./-](\d{1,4})(?!\d)", value)
    if len(matches) != 1:
        return None
    first, month, last = matches[0]
    if len(first) == 4:
        year, day = int(first), int(last)
    elif len(last) == 4:
        year, day = int(last), int(first)
    else:
        return None
    times = re.findall(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)", value)
    if len(times) > 1:
        return None
    try:
        date = datetime(year, int(month), day)
        if not times:
            return date.date().isoformat()
        hour, minute, second = times[0]
        return date.replace(hour=int(hour), minute=int(minute), second=int(second or 0)).isoformat()
    except ValueError:
        return None


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def parse_output(raw: str) -> tuple[ReceiptFields | None, list[str]]:
    if not isinstance(raw, str):
        return None, ["Model output must be a string"]
    if len(raw) > 32768:
        return None, ["Model output exceeds 32768 characters"]
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
        return ReceiptFields.model_validate(value), []
    except (ValueError, ValidationError) as error:
        return None, [f"Invalid extraction JSON: {error}"]


def ground(value: str | None, document: OCRDocument, field: str) -> FieldEvidence:
    if value is None:
        return FieldEvidence(
            match="empty", similarity=0, needs_review=True, reasons=["missing_value"]
        )
    query = canonical(value)
    best_score, best_lines = 0.0, []
    exact_spans = []
    lines = document.lines
    window = min(16, max(4, value.count("\n") + 2))
    for start in range(len(lines)):
        for size in range(1, min(window, len(lines) - start) + 1):
            span = lines[start : start + size]
            candidate = canonical(" ".join(line.text for line in span))
            exact = bool(re.search(r"(?<!\w)" + re.escape(query) + r"(?!\w)", candidate))
            similarity = (
                1.0 if exact else SequenceMatcher(None, query, candidate, autojunk=False).ratio()
            )
            if exact:
                exact_spans.append(span)
            if similarity > best_score or (
                similarity == best_score and len(span) < len(best_lines)
            ):
                best_score, best_lines = similarity, span
    if not best_lines or best_score < 0.65:
        return FieldEvidence(
            match="missing", similarity=best_score, needs_review=True, reasons=["not_found_in_ocr"]
        )
    confidence = min(line.score for line in best_lines)
    reasons = []
    match = "exact" if best_score == 1 else "fuzzy"
    if match != "exact":
        reasons.append("fuzzy_ocr_match")
    if confidence < 0.8:
        reasons.append("low_ocr_score")
    if field in ("TOTAL_COST", "TIMESTAMP") and exact_spans:
        minimum = min(len(span) for span in exact_spans)
        independent = {
            tuple(line.id for line in span) for span in exact_spans if len(span) == minimum
        }
        if len(independent) > 1:
            reasons.append("ambiguous_multiple_occurrences")
    return FieldEvidence(
        line_ids=[line.id for line in best_lines],
        match=match,
        similarity=best_score,
        ocr_score=confidence,
        needs_review=bool(reasons),
        reasons=reasons,
    )


def validate_extraction(raw: str, document: OCRDocument) -> dict:
    fields, errors = parse_output(raw)
    if fields is None:
        return {
            "fields": None,
            "normalized": {},
            "evidence": {},
            "json_valid": False,
            "needs_review": True,
            "errors": errors,
        }
    values = fields.model_dump()
    evidence = {field: ground(values[field], document, field) for field in FIELDS}
    normalized = {
        "SELLER": canonical(fields.SELLER) or None,
        "SELLER_ADDRESS": canonical(fields.SELLER_ADDRESS) or None,
        "TIMESTAMP": normalize_timestamp(fields.TIMESTAMP),
        "TOTAL_COST": normalize_amount(fields.TOTAL_COST),
    }
    for field in ("TIMESTAMP", "TOTAL_COST"):
        if values[field] is not None and normalized[field] is None:
            evidence[field].needs_review = True
            evidence[field].reasons.append("normalization_failed_or_ambiguous")
    return {
        "fields": fields,
        "normalized": normalized,
        "evidence": evidence,
        "json_valid": True,
        "needs_review": any(e.needs_review for e in evidence.values()),
        "errors": errors,
    }
