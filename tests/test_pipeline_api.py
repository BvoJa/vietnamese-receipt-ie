import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from receipt_ie.api import create_app
from receipt_ie.pipeline import ReceiptPipeline
from receipt_ie.schema import OCRDocument, OCRLine, ReceiptFields
from receipt_ie.storage import ReceiptStore, RevisionConflict


class StubOCR:
    def run(self, path):
        assert Path(path).is_file()
        return OCRDocument(
            image_sha256="stub",
            cache_key="stub",
            processed_image="stub.png",
            width=100,
            height=100,
            preprocessing={},
            engine={"stub": True},
            lines=[
                OCRLine(
                    id=0, text="Shop A", score=0.99, polygon=[(0, 0), (90, 0), (90, 10), (0, 10)]
                )
            ],
        )


class StubExtractor:
    def generate(self, document):
        return json.dumps(
            {"SELLER": "Shop A", "SELLER_ADDRESS": None, "TIMESTAMP": None, "TOTAL_COST": None}
        )

    def metadata(self):
        return {"stub": True}


def image_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (100, 100), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_pipeline_and_sqlite_history(tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(image_bytes())
    result = ReceiptPipeline(StubOCR(), StubExtractor()).extract(path)
    assert result.json_valid and result.needs_review
    assert result.latency_ms["total"] >= 0
    store = ReceiptStore(tmp_path / "store.sqlite")
    receipt_id = store.save(result)
    changed = ReceiptFields(SELLER="Shop B", SELLER_ADDRESS=None, TIMESTAMP=None, TOTAL_COST=None)
    assert store.correct(receipt_id, changed, 0, "tester", "correct seller") == 1
    with pytest.raises(RevisionConflict):
        store.correct(receipt_id, changed, 0, "tester", "stale edit")
    current = store.get(receipt_id)
    assert current["current_fields"]["SELLER"] == "Shop B"
    assert current["result"]["fields"]["SELLER"] == "Shop A"
    assert len(current["corrections"]) == 1


def test_http_upload_read_correct_and_conflict(tmp_path):
    client = TestClient(
        create_app(
            ReceiptPipeline(StubOCR(), StubExtractor()), ReceiptStore(tmp_path / "store.sqlite")
        )
    )
    assert client.get("/health").status_code == 200
    response = client.post("/extract", files={"file": ("receipt.png", image_bytes(), "image/png")})
    assert response.status_code == 200
    receipt_id = response.json()["id"]
    assert client.get(f"/receipts/{receipt_id}").json()["version"] == 0
    correction = {
        "fields": {"SELLER": "B", "SELLER_ADDRESS": None, "TIMESTAMP": None, "TOTAL_COST": None},
        "expected_version": 0,
        "actor": "reviewer",
    }
    endpoint = f"/receipts/{receipt_id}/corrections"
    assert client.put(endpoint, json=correction).status_code == 200
    assert client.put(endpoint, json=correction).status_code == 409
    assert client.get("/receipts/missing").status_code == 404
    assert client.post("/extract", files={"file": ("bad.png", b"not image")}).status_code == 400
    oversized = b"x" * (10 * 1024 * 1024 + 1)
    assert client.post("/extract", files={"file": ("big.png", oversized)}).status_code == 413


def test_http_inference_failure_is_explicit(tmp_path):
    class BrokenExtractor(StubExtractor):
        def generate(self, document):
            raise RuntimeError("CUDA unavailable")

    client = TestClient(
        create_app(
            ReceiptPipeline(StubOCR(), BrokenExtractor()), ReceiptStore(tmp_path / "store.sqlite")
        )
    )
    result = client.post("/extract", files={"file": ("r.png", image_bytes())})
    assert result.status_code == 503
    assert "Inference unavailable" in result.json()["detail"]


@pytest.mark.parametrize("error", [Image.DecompressionBombError, Image.DecompressionBombWarning])
def test_oversized_pixel_dimensions_rejected(tmp_path, monkeypatch, error):
    def reject(path):
        raise error("too many pixels")

    monkeypatch.setattr("receipt_ie.api.load_image", reject)
    client = TestClient(
        create_app(
            ReceiptPipeline(StubOCR(), StubExtractor()), ReceiptStore(tmp_path / "store.sqlite")
        )
    )
    assert client.post("/extract", files={"file": ("bomb.png", b"image")}).status_code == 400


def test_failed_vlm_retains_ocr_and_separate_stage_latency(tmp_path):
    class BrokenExtractor(StubExtractor):
        def generate(self, document):
            raise RuntimeError("model failed")

    path = tmp_path / "image.png"
    path.write_bytes(image_bytes())
    with pytest.raises(RuntimeError, match="model failed") as caught:
        ReceiptPipeline(StubOCR(), BrokenExtractor()).extract(path)
    context = caught.value.receipt_context
    assert context["ocr"]["lines"][0]["score"] == 0.99
    assert context["latency_ms"]["ocr"] >= 0
    assert context["latency_ms"]["vlm"] >= 0
    assert context["latency_ms"]["total"] >= context["latency_ms"]["vlm"]
