from types import SimpleNamespace

import pytest
from PIL import Image

from receipt_ie.io import sha256
from receipt_ie.training import ReceiptCollator, filter_by_context, mask_prompt

torch = pytest.importorskip("torch")


def test_assistant_only_loss_and_prefix_drift():
    full = torch.tensor([[1, 2, 3, 4, 5]])
    labels = mask_prompt(full, torch.tensor([[1, 2, 3]]))
    assert labels.tolist() == [[-100, -100, -100, 4, 5]]
    assert full.tolist() == [[1, 2, 3, 4, 5]]
    with pytest.raises(ValueError, match="prefix"):
        mask_prompt(full, torch.tensor([[1, 9]]))
    with pytest.raises(ValueError, match="prefix"):
        mask_prompt(full, full)


def _sample_row(tmp_path, name: str, seller: str):
    img = tmp_path / f"{name}.png"
    Image.new("RGB", (64, 64), "white").save(img)
    return {
        "id": name,
        "image_sha256": sha256(img),
        "ocr": {
            "cache_key": f"key-{name}",
            "processed_image": str(img),
            "image_sha256": sha256(img),
            "width": 64,
            "height": 64,
            "preprocessing": {"rotation_applied": 0},
            "engine": {"name": "paddleocr", "device": "cpu"},
            "lines": [
                {
                    "id": 0,
                    "text": seller,
                    "score": 0.99,
                    "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
                }
            ],
        },
        "fields": {
            "SELLER": seller,
            "SELLER_ADDRESS": None,
            "TIMESTAMP": None,
            "TOTAL_COST": None,
        },
    }


def test_receipt_collator_batches_and_filters_overlength(tmp_path):
    class FakeProcessor:
        tokenizer = SimpleNamespace(pad_token_id=99)

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            text = messages[1]["content"][1]["text"]
            suffix = "" if add_generation_prompt else messages[2]["content"][0]["text"]
            return f"{text}|{suffix}"

        def __call__(self, text, images, return_tensors="pt", padding=False):
            prompt_part, ans_part = text[0].split("|", 1)
            prompt_ids = [1, 2] + [10 + (i % 5) for i in range(len(prompt_part) // 20)]
            ans_ids = [20 + (i % 5) for i in range(max(1, len(ans_part) // 10))]
            ids = prompt_ids + ans_ids if ans_part else prompt_ids
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                "pixel_values": torch.ones((3, 4), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
            }

    row_short = _sample_row(tmp_path, "short", "Shop A")
    row_long = _sample_row(tmp_path, "long", "Shop " + "B" * 200)
    collator = ReceiptCollator(FakeProcessor(), max_context=600, max_new_tokens=512)
    batch = collator([row_short, row_long])
    assert batch["input_ids"].shape[0] == 2
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert batch["labels"].shape == batch["input_ids"].shape
    assert batch["pixel_values"].shape == (6, 4)
    assert batch["image_grid_thw"].shape == (2, 3)
    # Right-padded positions on the shorter sample must have attention_mask=0 and label=-100.
    assert batch["attention_mask"][0, -1].item() == 0
    assert batch["input_ids"][0, -1].item() == 99
    assert batch["labels"][0, -1].item() == -100

    strict_collator = ReceiptCollator(FakeProcessor(), max_context=526, max_new_tokens=512)
    kept, skipped = filter_by_context([row_short, row_long], strict_collator)
    assert [r["id"] for r in kept] == ["short"]
    assert skipped == ["long"]
    fitted = ReceiptCollator(FakeProcessor(), 526, fit_ocr_context=True)
    complete, labels = fitted._encode_example(row_long)
    assert complete["input_ids"].shape[1] <= 526
    assert (labels != -100).any()
    assert complete["pixel_values"].shape == (3, 4)
    assert len(row_long["ocr"]["lines"]) == 1


def test_answer_only_logits_preserve_qwen_causal_loss():
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3VLConfig(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "rope_scaling": {
                "rope_type": "default",
                "mrope_section": [1, 1, 2],
                "mrope_interleaved": True,
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "deepstack_visual_indexes": [0],
            "num_position_embeddings": 16,
        },
        image_token_id=60,
        video_token_id=59,
        vision_start_token_id=61,
        vision_end_token_id=62,
    )
    model = transformers.Qwen3VLForConditionalGeneration(config).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    labels = torch.tensor([[-100, -100, -100, -100, -100, -100, 7, 8]])
    with torch.no_grad():
        full = model(input_ids=ids, labels=labels)
        batch = ReceiptCollator(None, 100, assistant_only_logits=True)._loss_window(
            {"input_ids": ids, "labels": labels}
        )
        short = model(**batch)
    assert short.logits.shape[1] == 3
    torch.testing.assert_close(full.loss, short.loss)
