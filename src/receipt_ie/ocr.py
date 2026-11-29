"""PaddleOCR 3.x adapter with content- and configuration-addressed cache."""

import hashlib
import importlib.metadata
import json
import logging
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .io import sha256, write_json
from .preprocessing import PREPROCESS_VERSION, preprocess
from .schema import OCRDocument, OCRLine


def parse_paddle_result(result) -> list[OCRLine]:
    if "error" in result:
        raise RuntimeError(f"PaddleOCR: {result['error']}")
    texts, scores, polygons = result["rec_texts"], result["rec_scores"], result["rec_polys"]
    if not len(texts) == len(scores) == len(polygons):
        raise ValueError("PaddleOCR text/score/polygon lengths differ")
    lines = []
    for text, score, polygon in zip(texts, scores, polygons, strict=True):
        if str(text).strip():
            lines.append(
                OCRLine(
                    id=len(lines),
                    text=str(text),
                    score=float(score),
                    polygon=np.asarray(polygon).astype(float).tolist(),
                )
            )
    lines.sort(key=lambda line: (min(p[1] for p in line.polygon), min(p[0] for p in line.polygon)))
    for i, line in enumerate(lines):
        line.id = i
    return lines


class PaddleOCREngine:
    def __init__(
        self, cache_dir: str | Path, device: str = "cpu", recognition_batch_size: int = 16
    ):
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.recognition_batch_size = recognition_batch_size
        self._model = None
        self.cache_hits = self.cache_misses = 0

    def signature(self) -> dict:
        return {
            "paddleocr": importlib.metadata.version("paddleocr"),
            "paddlepaddle": importlib.metadata.version(
                "paddlepaddle-gpu" if self.device.startswith("gpu") else "paddlepaddle"
            ),
            "lang": "vi",
            "ocr_version": "PP-OCRv5",
            "device": self.device,
            "orientation": True,
            "unwarping": False,
            "textline_orientation": True,
            "preprocessing": PREPROCESS_VERSION,
            "recognition_batch_size": self.recognition_batch_size,
        }

    def run(self, path: str | Path) -> OCRDocument:
        return self.run_many([path])[0]

    def run_many(self, paths) -> list[OCRDocument]:
        pending, ordered = [], []
        for path in paths:
            item = self._prepare(path)
            ordered.append(item)
            if not isinstance(item, OCRDocument):
                pending.append(item)
        if pending:
            results = self._predict([np.asarray(item[0])[:, :, ::-1].copy() for item in pending])
            if len(results) != len(pending):
                raise RuntimeError("PaddleOCR batch result count mismatch")
            completed = iter(
                self._save(item, result) for item, result in zip(pending, results, strict=True)
            )
            return [item if isinstance(item, OCRDocument) else next(completed) for item in ordered]
        return ordered

    def _prepare(self, path):
        digest = sha256(path)
        signature = self.signature()
        key = hashlib.sha256((digest + json.dumps(signature, sort_keys=True)).encode()).hexdigest()
        metadata_path = self.cache_dir / f"{key}.json"
        image_path = self.cache_dir / f"{key}.png"
        if metadata_path.exists() and image_path.exists():
            self.cache_hits += 1
            document = OCRDocument.model_validate_json(metadata_path.read_text())
            document.processed_image = str(image_path)
            return document
        self.cache_misses += 1
        image, metadata = preprocess(path)
        return image, metadata, digest, signature, key, metadata_path, image_path

    def _predict(self, images):
        root_logger = logging.getLogger()
        log_level = root_logger.level
        try:
            if self._model is None:
                from paddleocr import PaddleOCR

                self._model = PaddleOCR(
                    lang="vi",
                    ocr_version="PP-OCRv5",
                    device=self.device,
                    text_recognition_batch_size=self.recognition_batch_size,
                    textline_orientation_batch_size=self.recognition_batch_size,
                    use_doc_orientation_classify=True,
                    use_doc_unwarping=False,
                    use_textline_orientation=True,
                )
            results = self._model.predict(images if len(images) > 1 else images[0])
        finally:
            # Paddle's imports can change the application's root log level.
            root_logger.setLevel(log_level)
        return results

    def _save(self, item, result):
        image, metadata, digest, signature, key, metadata_path, image_path = item
        lines = parse_paddle_result(result)
        preprocessor = result["doc_preprocessor_res"]
        image = Image.fromarray(np.asarray(preprocessor["output_img"])[:, :, ::-1].astype("uint8"))
        metadata["orientation_degrees"] = int(preprocessor["angle"])
        fd, temporary = tempfile.mkstemp(dir=self.cache_dir, suffix=".png")
        os.close(fd)
        try:
            image.save(temporary)
            os.replace(temporary, image_path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        document = OCRDocument(
            image_sha256=digest,
            cache_key=key,
            processed_image=str(image_path),
            width=image.width,
            height=image.height,
            lines=lines,
            preprocessing=metadata,
            engine=signature,
        )
        write_json(metadata_path, document.model_dump())
        return document


def cache_manifest(manifest: Path, output: Path, engine: PaddleOCREngine) -> int:
    from .io import read_jsonl, write_jsonl

    records = read_jsonl(manifest)
    result = []
    for record in records:
        if sha256(record["image"]) != record["image_sha256"]:
            raise ValueError(f"Source image changed since splitting: {record['id']}")
        ocr = engine.run(record["image"])
        result.append({**record, "ocr": ocr.model_dump()})
    write_jsonl(output, result)
    return len(result)


def create_ocr_engine(cache_dir, device="cpu", backend="paddle"):
    if backend == "viesvtr":
        from .viesvtr_ocr import PaddleVieSVTREngine

        return PaddleVieSVTREngine(cache_dir, device=device)
    if backend != "paddle":
        raise ValueError(f"Unknown OCR backend: {backend}")
    return PaddleOCREngine(cache_dir, device)
