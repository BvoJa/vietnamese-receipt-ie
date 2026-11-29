# Vietnamese Receipt Information Extraction with OCR and VLM

End-to-end Vietnamese receipt extraction pipeline combining **PaddleOCR**, **VieSVTR**, and **Qwen3-VL-2B** (LoRA) to extract four MC-OCR fields (`SELLER`, `SELLER_ADDRESS`, `TIMESTAMP`, `TOTAL_COST`) into structured JSON.

## Key Features
- **OCR + VLM Pipeline**: Image preprocessing (EXIF, conservative crop, deskew, orientation correction), PaddleOCR / VieSVTR recognition with SHA256-keyed caching, and Qwen3-VL-2B LoRA fine-tuning on images + spatial OCR features.
- **Validation & Leakage-Safe Split**: Pydantic schema validation, date/amount normalization, OCR-grounded verification, and transitive group splitting across `1,091` audited images (`150` groups).
- **Serving & Optimization**: Dockerized **FastAPI** + **SQLite** service with **TensorRT-LLM INT4 AWQ** optimization.

## Results (327 Test Receipts)
- **Macro Field-Level Normalized EM**: `70.95%`
- **End-to-End Latency**: `594 ms` (`9.6x` faster than PyTorch FP16 baseline)
- **Active VRAM**: `~4.4 GiB` (`27%` lower)

## Quick Start
```bash
uv sync --frozen --extra ocr --extra vlm --extra serve --extra dev
pytest -q
```
