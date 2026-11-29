"""Isolated Paddle GPU stage; exiting releases both GPUs before torchrun."""

import argparse
import logging
import time
from pathlib import Path

from .io import read_jsonl, sha256, write_json, write_jsonl
from .ocr import PaddleOCREngine
from .schema import OCRDocument


class CachedOCREngine:
    def __init__(self, rows):
        self.documents = {
            row["image_sha256"]: OCRDocument.model_validate(row["ocr"]) for row in rows
        }

    def run(self, path):
        document = self.documents[sha256(path)]
        if not Path(document.processed_image).is_file():
            raise FileNotFoundError(document.processed_image)
        return document


def cache_split(manifest, output, engine, batch_size):
    if batch_size < 2:
        raise ValueError("Multi-GPU OCR needs batch_size >= 2")
    rows = read_jsonl(manifest)
    enriched = []
    start = time.perf_counter()
    hits, misses = getattr(engine, "cache_hits", 0), getattr(engine, "cache_misses", 0)
    for offset in range(0, len(rows), batch_size):
        chunk = rows[offset : offset + batch_size]
        for row in chunk:
            if sha256(row["image"]) != row["image_sha256"]:
                raise ValueError(f"Image changed: {row['id']}")
        documents = engine.run_many([row["image"] for row in chunk])
        if len(documents) != len(chunk):
            raise ValueError("OCR batch lost records")
        enriched.extend(
            {**row, "ocr": doc.model_dump()} for row, doc in zip(chunk, documents, strict=True)
        )
        write_jsonl(output, enriched)
        logging.info("GPU OCR %s: %d/%d", Path(manifest).stem, len(enriched), len(rows))
    return {
        "documents": len(rows),
        "seconds": time.perf_counter() - start,
        "cache_hits": getattr(engine, "cache_hits", 0) - hits,
        "cache_misses": getattr(engine, "cache_misses", 0) - misses,
    }


def main():
    import paddle

    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--backend", choices=["paddle", "viesvtr"], default="paddle")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 2:
        raise RuntimeError("GPU PaddlePaddle and two visible CUDA GPUs are required")
    if args.backend == "viesvtr":
        from .viesvtr_ocr import PaddleVieSVTREngine

        engine = PaddleVieSVTREngine(args.cache, device="gpu:0,1")
    else:
        engine = PaddleOCREngine(args.cache, device="gpu:0,1", recognition_batch_size=32)
    report = {}
    for split in ("train", "validation", "test"):
        if not (args.splits / f"{split}.jsonl").exists():
            if split == "validation":
                continue
            raise FileNotFoundError(args.splits / f"{split}.jsonl")
        report[split] = cache_split(
            args.splits / f"{split}.jsonl",
            args.splits / f"{split}_ocr.jsonl",
            engine,
            args.batch_size,
        )
    if engine._model is not None and not engine._model.paddlex_pipeline.multi_device_inference:
        raise RuntimeError("PaddleOCR did not enable native multi-GPU dispatch")
    write_json(args.splits / "ocr_timing.json", report)
    if hasattr(engine, "close"):
        engine.close()


if __name__ == "__main__":
    main()
