"""Offline smoke test: real Qwen processor, tiny random Qwen model, one LoRA update.

This checks API and loss wiring, not pretrained extraction quality or GPU memory.
Download the official processor first, then pass --processor to its local directory.
"""

import argparse
import re
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from receipt_ie.io import write_json
from receipt_ie.schema import OCRDocument, OCRLine
from receipt_ie.training import LORA_TARGETS, ReceiptCollator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processor", required=True)
    parser.add_argument("--input-version", choices=["v1", "v4"], default="v1")
    parser.add_argument("--output", type=Path, default=Path("artifacts/smoke/vlm_check.json"))
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    path = args.output.parent / "tiny.png"
    Image.new("RGB", (128, 256), "white").save(path)
    processor = AutoProcessor.from_pretrained(
        args.processor, local_files_only=True, min_pixels=65536, max_pixels=65536
    )
    document = OCRDocument(
        image_sha256="synthetic",
        cache_key="synthetic",
        processed_image=str(path),
        width=128,
        height=256,
        preprocessing={},
        engine={"synthetic": True},
        lines=[
            OCRLine(
                id=0, text="Cửa hàng A", score=0.9, polygon=[(0, 0), (100, 0), (100, 20), (0, 20)]
            )
        ],
    )
    row = {
        "id": "synthetic",
        "ocr": document.model_dump(),
        "fields": {
            "SELLER": "Cửa hàng A",
            "SELLER_ADDRESS": None,
            "TIMESTAMP": None,
            "TOTAL_COST": None,
        },
    }
    batch = ReceiptCollator(
        processor, 4096, assistant_only_logits=True, input_version=args.input_version
    )([row])
    config = Qwen3VLConfig(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 151936,
            "rope_scaling": {
                "rope_type": "default",
                "mrope_section": [1, 1, 2],
                "mrope_interleaved": True,
            },
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "deepstack_visual_indexes": [0],
            "num_position_embeddings": 16,
        },
        image_token_id=151655,
        video_token_id=151656,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
    )
    model = Qwen3VLForConditionalGeneration(config)
    target = LORA_TARGETS
    matched = [name for name, _ in model.named_modules() if re.fullmatch(target, name)]
    assert len(matched) == 8, matched
    model = get_peft_model(
        model, LoraConfig(r=2, lora_alpha=4, task_type="CAUSAL_LM", target_modules=target)
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    assert all("lora_" in name and "visual" not in name for name in before)
    outputs = model(**batch)
    assert torch.isfinite(outputs.loss)
    outputs.loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad
    )
    optimizer.step()
    assert any(
        not torch.equal(before[name], p) for name, p in model.named_parameters() if name in before
    )
    adapter_dir = args.output.parent / "tiny_adapter"
    model.save_pretrained(adapter_dir)
    reloaded = PeftModel.from_pretrained(Qwen3VLForConditionalGeneration(config), adapter_dir)
    with torch.inference_mode():
        assert torch.isfinite(reloaded(**batch).loss)
    result = {
        "processor": args.processor,
        "tiny_random_model": True,
        "input_version": args.input_version,
        "gradient_update_verified": True,
        "image_plus_ocr_forward_backward": "passed",
        "adapter_save_reload": "passed",
        "lora_targets_matched": len(matched),
        "input_tokens": batch["input_ids"].shape[1],
        "supervised_tokens": int((batch["labels"] != -100).sum()),
        "not_verified": [
            "full pretrained weights",
            "CUDA",
            "4bit kernels",
            "2xT4 DDP",
            "MC-OCR quality",
        ],
    }
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
