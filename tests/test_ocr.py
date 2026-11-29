import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from receipt_ie.ocr import PaddleOCREngine, parse_paddle_result
from receipt_ie.preprocessing import crop_paper, deskew, load_image, preprocess


def test_paddle_contract_and_sorting():
    result = {
        "rec_texts": ["below", "above", ""],
        "rec_scores": np.array([0.8, 0.9, 0.1]),
        "rec_polys": np.array(
            [
                [[0, 20], [10, 20], [10, 30], [0, 30]],
                [[0, 0], [10, 0], [10, 10], [0, 10]],
                [[0, 40], [10, 40], [10, 50], [0, 50]],
            ]
        ),
    }
    lines = parse_paddle_result(result)
    assert [(line.id, line.text) for line in lines] == [(0, "above"), (1, "below")]
    result["rec_scores"] = []
    with pytest.raises(ValueError, match="lengths"):
        parse_paddle_result(result)


def test_crop_and_deskew(tmp_path):
    image = Image.new("RGB", (600, 800), "#222222")
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 40, 550, 760), fill="white")
    cropped, box = crop_paper(image)
    assert cropped.width < image.width and box[0] < 50
    paper = Image.new("RGB", (500, 700), "white")
    draw = ImageDraw.Draw(paper)
    for y in range(50, 650, 35):
        draw.rectangle((40, y, 430, y + 5), fill="black")
    tilted = paper.rotate(4, expand=True, fillcolor="white")
    _, angle = deskew(tilted)
    assert abs(angle + 4) <= 0.5
    source = tmp_path / "input.png"
    image.save(source)
    result, metadata = preprocess(source)
    assert result.mode == "RGB"
    assert metadata["coordinate_space"] == "processed_image"


def test_invalid_image(tmp_path):
    path = tmp_path / "tiny.png"
    Image.new("RGB", (10, 10)).save(path)
    with pytest.raises(ValueError, match="32x32"):
        load_image(path)


def test_cache_reuses_transformed_image(tmp_path, monkeypatch):
    path = tmp_path / "input.png"
    Image.new("RGB", (80, 120), "white").save(path)
    engine = PaddleOCREngine(tmp_path / "cache")
    monkeypatch.setattr(engine, "signature", lambda: {"test": "contract"})

    class FakePaddle:
        calls = 0

        def predict(self, image):
            self.calls += 1
            rotated = np.rot90(image)
            return [
                {
                    "rec_texts": ["A"],
                    "rec_scores": [0.9],
                    "rec_polys": [[[0, 0], [10, 0], [10, 10], [0, 10]]],
                    "doc_preprocessor_res": {"angle": 90, "output_img": rotated},
                }
            ]

    engine._model = FakePaddle()
    first = engine.run(path)
    second = engine.run(path)
    assert first == second
    assert first.width > first.height
    assert engine._model.calls == 1


@pytest.mark.parametrize("failure", [None, "constructor", "predict"])
def test_paddle_cannot_silence_application_progress(tmp_path, monkeypatch, caplog, failure):
    path = tmp_path / "receipt.png"
    Image.new("RGB", (80, 120), "white").save(path)
    engine = PaddleOCREngine(tmp_path / "cache")
    monkeypatch.setattr(engine, "signature", lambda: {"test": "logging"})

    class FakePaddle:
        def __init__(self, **kwargs):
            logging.getLogger().setLevel(logging.WARNING)
            if failure == "constructor":
                raise RuntimeError("constructor failed")

        def predict(self, image):
            logging.getLogger().setLevel(logging.ERROR)
            if failure == "predict":
                raise RuntimeError("predict failed")
            return [
                {
                    "rec_texts": ["A"],
                    "rec_scores": [0.9],
                    "rec_polys": [[[0, 0], [10, 0], [10, 10], [0, 10]]],
                    "doc_preprocessor_res": {"angle": 0, "output_img": image},
                }
            ]

    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=FakePaddle))
    with caplog.at_level(logging.INFO):
        if failure:
            with pytest.raises(RuntimeError):
                engine.run(path)
        else:
            engine.run(path)
        assert logging.getLogger().level == logging.INFO
        logging.getLogger("receipt_ie.evaluation").info("Evaluation progress remains visible")
        assert "Evaluation progress remains visible" in caplog.text


def test_batch_preserves_order_and_reuses_cache(tmp_path, monkeypatch):
    paths = []
    for color in (50, 100, 150, 200):
        path = tmp_path / f"{color}.png"
        Image.new("RGB", (80, 120), (color, color, color)).save(path)
        paths.append(path)
    engine = PaddleOCREngine(tmp_path / "batch")
    monkeypatch.setattr(engine, "signature", lambda: {"test": "batch"})

    class Fake:
        sizes = []

        def predict(self, images):
            if isinstance(images, np.ndarray):
                images = [images]
            self.sizes.append(len(images))
            return [
                {
                    "rec_texts": [str(round(float(im.mean())))],
                    "rec_scores": [0.9],
                    "rec_polys": [[[0, 0], [10, 0], [10, 10], [0, 10]]],
                    "doc_preprocessor_res": {"angle": 0, "output_img": im},
                }
                for im in images
            ]

    engine._model = Fake()
    assert [d.lines[0].text for d in engine.run_many(paths[:3])] == ["50", "100", "150"]
    assert [d.lines[0].text for d in engine.run_many([paths[2], paths[3], paths[0]])] == [
        "150",
        "200",
        "50",
    ]
    assert engine._model.sizes == [3, 1]


def test_batch_refuses_missing_paddle_results(tmp_path, monkeypatch):
    path = tmp_path / "receipt.png"
    Image.new("RGB", (80, 120), "white").save(path)
    engine = PaddleOCREngine(tmp_path / "batch")
    monkeypatch.setattr(engine, "signature", lambda: {"test": "missing"})
    engine._model = SimpleNamespace(predict=lambda images: [])
    with pytest.raises(RuntimeError, match="count mismatch"):
        engine.run_many([path, path])
    assert not list((tmp_path / "batch").glob("*.json"))
