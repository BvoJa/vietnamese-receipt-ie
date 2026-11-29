"""Minimal HTTP transport; no UI and no second extraction implementation."""

import logging
import os
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from .pipeline import ReceiptPipeline
from .preprocessing import load_image
from .schema import ReceiptFields
from .storage import ReceiptStore, RevisionConflict

MAX_UPLOAD = 10 * 1024 * 1024
logger = logging.getLogger(__name__)


class Correction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fields: ReceiptFields
    expected_version: int = Field(ge=0)
    actor: str = Field(min_length=1, max_length=100)
    note: str = Field(default="", max_length=2000)


def create_app(
    pipeline: ReceiptPipeline | None = None, store: ReceiptStore | None = None
) -> FastAPI:
    if pipeline is None:
        from .ocr import create_ocr_engine
        from .vlm import MODEL_REVISION, QwenExtractor

        pipeline = ReceiptPipeline(
            create_ocr_engine(
                os.getenv("RECEIPT_OCR_CACHE", "artifacts/ocr"),
                backend=os.getenv("RECEIPT_OCR_BACKEND", "paddle"),
            ),
            QwenExtractor(
                adapter=os.getenv("RECEIPT_ADAPTER"),
                revision=os.getenv("RECEIPT_MODEL_REVISION", MODEL_REVISION),
                max_pixels=int(os.getenv("RECEIPT_MAX_PIXELS", "589824")),
                max_context=int(os.getenv("RECEIPT_MAX_CONTEXT", "4096")),
                max_new_tokens=int(os.getenv("RECEIPT_MAX_NEW_TOKENS", "512")),
            ),
        )
    store = store or ReceiptStore(os.getenv("RECEIPT_DATABASE", "artifacts/receipts.sqlite"))
    app = FastAPI(title="Vietnamese Receipt Information Extraction", version="0.1.0")
    lock = threading.Lock()

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model_loaded": getattr(pipeline.extractor, "model", None) is not None,
        }

    @app.post("/extract")
    def extract(file: UploadFile):
        path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".image", delete=False) as temporary:
                path = Path(temporary.name)
                total = 0
                while chunk := file.file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_UPLOAD:
                        raise HTTPException(413, "Image exceeds 10 MiB")
                    temporary.write(chunk)
            try:
                load_image(path)
            except (
                OSError,
                ValueError,
                UnidentifiedImageError,
                Image.DecompressionBombWarning,
                Image.DecompressionBombError,
            ) as error:
                raise HTTPException(
                    400, "Upload is not a supported, valid receipt image"
                ) from error
            with lock:
                try:
                    result = pipeline.extract(path)
                except Exception as error:
                    logger.exception("Receipt inference failed")
                    raise HTTPException(
                        503, "Inference unavailable; check model, CUDA and server logs"
                    ) from error
            receipt_id = store.save(result)
            return {"id": receipt_id, "version": 0, "result": result.model_dump(mode="json")}
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
            file.file.close()

    @app.get("/receipts/{receipt_id}")
    def get_receipt(receipt_id: str):
        try:
            return store.get(receipt_id)
        except KeyError as error:
            raise HTTPException(404, "Receipt not found") from error

    @app.put("/receipts/{receipt_id}/corrections")
    def correct(receipt_id: str, correction: Correction):
        try:
            version = store.correct(
                receipt_id, **correction.model_dump(exclude={"fields"}), fields=correction.fields
            )
            return {"id": receipt_id, "version": version}
        except KeyError as error:
            raise HTTPException(404, "Receipt not found") from error
        except RevisionConflict as error:
            raise HTTPException(409, str(error)) from error

    return app
