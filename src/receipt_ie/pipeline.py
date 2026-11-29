"""The same extraction path is used by CLI, evaluation and HTTP serving."""

import time

from .schema import ExtractionResult
from .validation import validate_extraction


class ReceiptPipeline:
    def __init__(self, ocr, extractor):
        self.ocr, self.extractor = ocr, extractor

    def extract(self, path) -> ExtractionResult:
        start = time.perf_counter()
        document = self.ocr.run(path)
        after_ocr = time.perf_counter()
        try:
            raw = self.extractor.generate(document)
        except Exception as error:
            now = time.perf_counter()
            error.receipt_context = {
                "ocr": document.model_dump(mode="json"),
                "latency_ms": {
                    "ocr": (after_ocr - start) * 1000,
                    "vlm": (now - after_ocr) * 1000,
                    "total": (now - start) * 1000,
                },
            }
            raise
        after_vlm = time.perf_counter()
        validated = validate_extraction(raw, document)
        after_validation = time.perf_counter()
        return ExtractionResult(
            **validated,
            raw_output=raw,
            ocr=document,
            model=self.extractor.metadata(),
            latency_ms={
                "ocr": (after_ocr - start) * 1000,
                "vlm": (after_vlm - after_ocr) * 1000,
                "validation": (after_validation - after_vlm) * 1000,
                "total": (after_validation - start) * 1000,
            },
        )
