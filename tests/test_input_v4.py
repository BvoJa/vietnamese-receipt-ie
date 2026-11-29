import json
from pathlib import Path

import pytest
from PIL import Image

from receipt_ie.input_v4 import messages_for, normalized_box, prepare_input
from receipt_ie.schema import OCRDocument, OCRLine
from receipt_ie.training import ReceiptCollator

torch = pytest.importorskip("torch")


class Processor:
    """Character-token fake: detects prompt drift without model downloads."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = ""
        for message in messages:
            text += f"|{message['role']}|" + "".join(
                part.get("text", "<image>") for part in message["content"]
            )
        return text + ("|assistant|" if add_generation_prompt else "")

    def __call__(self, text, images, **kwargs):
        ids = torch.tensor([[ord(c) for c in text[0]]])
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "pixel_values": torch.ones(3, 4),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }


def document(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (100, 200), "white").save(path)
    lines = [
        OCRLine(
            id=i,
            text=("Tổng tiền 150.000" if i == 8 else "item " + "a" * 100),
            score=0.987,
            polygon=[(10, i * 20), (90, i * 20), (90, i * 20 + 10), (10, i * 20 + 10)],
        )
        for i in range(10)
    ]
    return OCRDocument(
        image_sha256="hash",
        cache_key="key",
        processed_image=str(path),
        width=100,
        height=200,
        lines=lines,
        preprocessing={},
        engine={},
    )


def test_compact_boxes_confidence_and_shared_input(tmp_path):
    doc = document(tmp_path)
    assert normalized_box(doc.lines[0], doc) == [100, 0, 900, 50]
    prompt_text = json.dumps(messages_for(doc, doc.lines), ensure_ascii=False)
    assert "score=" not in prompt_text and "0.987" not in prompt_text
    image = Image.open(doc.processed_image)
    processor = Processor()
    _, inputs, audit = prepare_input(processor, doc, image, 1600, 300)
    assert inputs["input_ids"].shape[1] + 300 <= 1600
    assert audit["omitted_line_ids"]
    assert 8 in audit["selected_line_ids"]
    assert audit["selected_line_ids"] == sorted(audit["selected_line_ids"])
    assert len(doc.lines) == 10 and doc.lines[8].score == 0.987
    fields = {
        "SELLER": "A",
        "SELLER_ADDRESS": "12 A\nHà Nội",
        "TIMESTAMP": None,
        "TOTAL_COST": "Tổng tiền\n150.000",
    }
    row = {"id": "test", "ocr": doc.model_dump(), "fields": fields}
    collator = ReceiptCollator(processor, 1600, 300, input_version="v4")
    complete, labels = collator._encode_example(row)
    length = inputs["input_ids"].shape[1]
    assert torch.equal(complete["input_ids"][:, :length], inputs["input_ids"])
    assert (labels[:, :length] == -100).all()
    assert (labels[:, length:] != -100).all()
    assert complete["input_ids"].shape[1] <= 1600
    assert torch.equal(complete["pixel_values"], inputs["pixel_values"])
    # No selection when full OCR fits.
    _, _, full = prepare_input(processor, doc, image, 10000, 300)
    assert full["selected_line_ids"] == list(range(10))
    with pytest.raises(ValueError, match="visual tokens"):
        prepare_input(processor, doc, image, 10, 5)


def test_v4_config_contract():
    config = json.loads((Path(__file__).parents[1] / "configs/kaggle_train_2b_v4.json").read_text())
    assert config["epochs"] == 1 and config["learning_rate"] == 1e-4
    assert config["max_context"] == config["eval_max_context"] == 4096
    assert config["max_pixels"] == 524288 and config["pixel_fallback"] == 262144
    assert config["per_device_train_batch_size"] * config["gradient_accumulation_steps"] * 2 == 8
    assert config["assistant_only_logits"] and not config["filter_overlength"]
