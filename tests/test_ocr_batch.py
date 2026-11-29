from pathlib import Path

import pytest
from PIL import Image

from receipt_ie.io import read_jsonl, sha256, write_jsonl
from receipt_ie.ocr_batch import CachedOCREngine, cache_split
from receipt_ie.schema import OCRDocument


def test_gpu_chunks_keep_every_record_and_cached_eval_needs_no_paddle(tmp_path):
    rows = []
    for i in range(5):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (64, 64), (i, i, i)).save(path)
        rows.append({"id": str(i), "image": str(path), "image_sha256": sha256(path)})
    manifest, output = tmp_path / "source.jsonl", tmp_path / "ocr.jsonl"
    write_jsonl(manifest, rows)

    class Engine:
        batches = []

        def run_many(self, paths):
            self.batches.append(len(paths))
            return [
                OCRDocument(
                    image_sha256=sha256(p),
                    cache_key=sha256(p),
                    processed_image=str(p),
                    width=64,
                    height=64,
                    lines=[],
                    preprocessing={},
                    engine={"device": "gpu:0,1"},
                )
                for p in paths
            ]

    engine = Engine()
    report = cache_split(manifest, output, engine, 2)
    assert engine.batches == [2, 2, 1]
    assert report["documents"] == 5
    enriched = read_jsonl(output)
    assert [r["id"] for r in enriched] == [r["id"] for r in rows]
    cached = CachedOCREngine(enriched)
    assert cached.run(rows[0]["image"]).image_sha256 == rows[0]["image_sha256"]
    Path(rows[0]["image"]).write_bytes(b"changed")
    with pytest.raises(KeyError):
        cached.run(rows[0]["image"])
    with pytest.raises(ValueError, match="Image changed"):
        cache_split(manifest, tmp_path / "bad.jsonl", engine, 2)
