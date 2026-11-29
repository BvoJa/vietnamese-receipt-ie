import json

import pytest

from receipt_ie.schema import OCRDocument, OCRLine
from receipt_ie.validation import ground, normalize_amount, normalize_timestamp, validate_extraction


@pytest.fixture
def document():
    texts = ["CỬA HÀNG AN NHIÊN", "12 Trần Phú", "Hà Nội", "25/11/2026 12:30", "Tổng: 50.000đ"]
    return OCRDocument(
        image_sha256="x",
        cache_key="x",
        processed_image="x.png",
        width=100,
        height=200,
        preprocessing={},
        engine={},
        lines=[
            OCRLine(
                id=i,
                text=text,
                score=0.95,
                polygon=[(0, i * 20), (90, i * 20), (90, i * 20 + 10), (0, i * 20 + 10)],
            )
            for i, text in enumerate(texts)
        ],
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("150.000đ", "150000"),
        ("150,000 VND", "150000"),
        ("150000", "150000"),
        ("120.000,50", "120000.5"),
        ("120,000.50", "120000.5"),
        ("0", "0"),
        ("12.34.567", None),
        ("-50.000", None),
        ("Tạm 10.000 tổng 20.000", None),
        (None, None),
        ("abc", None),
        ("100.00", "100"),
    ],
)
def test_amount(raw, expected):
    assert normalize_amount(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Ngày: 25/11/2026-12:30", "2026-11-25T12:30:00"),
        ("2026-11-25 12:30:20", "2026-11-25T12:30:20"),
        ("29/02/2024", "2024-02-29"),
        ("29/02/2025", None),
        ("25/11/26", None),
        ("25/11/2026 25:30", None),
        ("01/02/2026 02/02/2026", None),
    ],
)
def test_timestamp(raw, expected):
    assert normalize_timestamp(raw) == expected


def test_valid_grounded(document):
    raw = json.dumps(
        {
            "SELLER": "CỬA HÀNG AN NHIÊN",
            "SELLER_ADDRESS": "12 Trần Phú\nHà Nội",
            "TIMESTAMP": "25/11/2026 12:30",
            "TOTAL_COST": "50.000đ",
        }
    )
    result = validate_extraction(raw, document)
    assert result["json_valid"] and not result["needs_review"]
    assert result["evidence"]["SELLER_ADDRESS"].line_ids == [1, 2]
    assert result["normalized"]["TOTAL_COST"] == "50000"


@pytest.mark.parametrize(
    "raw",
    [
        "```json\n{}\n```",
        "{}",
        "[]",
        '{"SELLER":"a","SELLER":"b","SELLER_ADDRESS":null,"TIMESTAMP":null,"TOTAL_COST":null}',
        '{"SELLER":4,"SELLER_ADDRESS":null,"TIMESTAMP":null,"TOTAL_COST":null}',
    ],
)
def test_invalid_json(raw, document):
    result = validate_extraction(raw, document)
    assert not result["json_valid"] and result["needs_review"]


def test_hallucination_and_low_confidence(document):
    assert ground("Công ty không tồn tại", document, "SELLER").needs_review
    assert ground("5", document, "TOTAL_COST").match != "exact"
    document.lines[0].score = 0.3
    assert "low_ocr_score" in ground(document.lines[0].text, document, "SELLER").reasons
