import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from receipt_ie.ocr_quality import sample_train
from receipt_ie.viesvtr_ocr import PaddleVieSVTREngine


def test_official_wrapper_is_unmodified_and_attributed():
    root = Path(__file__).parents[1] / "src/receipt_ie/_vendor/viesvtr"
    proof = json.loads((root / "PROVENANCE.json").read_text())
    assert proof["revision"] == "61bcfb92a1010a01b8d7ed59961419667abe655f"
    for name, digest in proof["sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    assert "NON-COMMERCIAL" in (root / "LICENSE").read_text()


def test_hybrid_shards_preserve_order_and_native_thread_ownership(tmp_path, monkeypatch):
    owners = []

    class Worker:
        def __init__(self, device):
            self.owner = threading.get_ident()
            owners.append(self.owner)

        def run(self, images):
            assert threading.get_ident() == self.owner
            return [int(image[0, 0, 0]) for image in images]

    monkeypatch.setattr("receipt_ie.viesvtr_ocr.DetectionRecognitionWorker", Worker)
    engine = PaddleVieSVTREngine(tmp_path, device="gpu:0,1")
    images = [np.full((2, 3, 3), i, dtype=np.uint8) for i in range(7)]
    try:
        assert engine._predict(images) == list(range(7))
        assert engine._predict(images[:3]) == list(range(3))
        assert engine._predict(images[-1:]) == [6]
        assert len(owners) == 2
        assert owners[0] != owners[1]
    finally:
        engine.close()


def test_train_quality_selection_is_deterministic_and_bounded():
    rows = [{"id": str(i)} for i in range(20)]
    assert sample_train(rows, 12) == sample_train(rows, 12)
    assert len(sample_train(rows, 100)) == 20
    assert all(row in rows for row in sample_train(rows, 12))
    with pytest.raises(ValueError):
        sample_train([], 12)


def test_cpu_wrapper_preprocessing_and_ctc():
    from receipt_ie._vendor.viesvtr.charset import Charset
    from receipt_ie._vendor.viesvtr.infer import decode, preprocess

    x = preprocess(np.full((32, 123, 3), 255, dtype=np.uint8))
    assert x.shape == (1, 3, 64, 248)
    assert x.dtype == np.float32 and (x == 1).all()
    logits = np.full((4, len(Charset())), -50, dtype=np.float32)
    logits[:, 0] = 50
    text, confidence = decode(logits)
    assert text == "" and confidence == 0
