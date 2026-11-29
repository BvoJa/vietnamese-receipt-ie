"""Strict boundaries for annotations, OCR, model output and reviewed results."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

FIELDS = ("SELLER", "SELLER_ADDRESS", "TIMESTAMP", "TOTAL_COST")


class ReceiptFields(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    SELLER: str | None
    SELLER_ADDRESS: str | None
    TIMESTAMP: str | None
    TOTAL_COST: str | None

    @field_validator("SELLER", "SELLER_ADDRESS", "TIMESTAMP", "TOTAL_COST")
    @classmethod
    def clean(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if len(value) > 2048:
            raise ValueError("Field exceeds 2048 characters")
        return value or None


class OCRLine(BaseModel):
    id: int = Field(ge=0)
    text: str
    score: float = Field(ge=0, le=1)
    polygon: list[tuple[float, float]] = Field(min_length=4, max_length=4)


class OCRDocument(BaseModel):
    image_sha256: str
    cache_key: str
    processed_image: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    lines: list[OCRLine]
    preprocessing: dict
    engine: dict


class FieldEvidence(BaseModel):
    line_ids: list[int] = Field(default_factory=list)
    match: Literal["exact", "fuzzy", "missing", "empty"]
    similarity: float = Field(ge=0, le=1)
    ocr_score: float | None = None
    needs_review: bool
    reasons: list[str] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    fields: ReceiptFields | None
    normalized: dict[str, str | None]
    evidence: dict[str, FieldEvidence]
    json_valid: bool
    raw_output: str
    needs_review: bool
    errors: list[str]
    latency_ms: dict[str, float]
    ocr: OCRDocument
    model: dict
