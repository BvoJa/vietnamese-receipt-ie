"""LoRA / QLoRA training; one T4-local model per DDP rank, assistant-only loss."""

import json
import logging
import os
from pathlib import Path

from PIL import Image

from .data import assert_disjoint
from .io import read_jsonl, sha256, write_json
from .schema import OCRDocument, ReceiptFields
from .vlm import MODEL_ID, MODEL_REVISION, PROMPT_VERSION, encode, load_processor, messages_for

logger = logging.getLogger(__name__)
LORA_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"


def mask_prompt(input_ids, prompt_ids):
    """Reject template drift instead of silently training on user/image tokens."""
    length = prompt_ids.shape[-1]
    if length >= input_ids.shape[-1] or not (input_ids[:, :length] == prompt_ids).all():
        raise ValueError("Chat prompt is not an exact prefix of the training sequence")
    labels = input_ids.clone()
    labels[:, :length] = -100
    return labels


class ReceiptCollator:
    def __init__(
        self,
        processor,
        max_context: int,
        max_new_tokens: int = 512,
        assistant_only_logits: bool = False,
        fit_ocr_context: bool = False,
        input_version: str = "v1",
    ):
        self.processor, self.max_context = processor, max_context
        self.max_new_tokens = max_new_tokens
        self.assistant_only_logits = assistant_only_logits
        self.fit_ocr_context = fit_ocr_context
        self.input_version = input_version

    def _loss_window(self, batch):
        if self.assistant_only_logits:
            positions = (batch["labels"] != -100).nonzero()
            if not len(positions):
                raise ValueError("Training batch has no supervised answer tokens")
            # Include the preceding token because causal loss shifts labels by one.
            keep = min(
                batch["labels"].shape[1], batch["labels"].shape[1] - int(positions[:, 1].min()) + 1
            )
            batch["labels"] = batch["labels"][:, -keep:]
            batch["logits_to_keep"] = keep
        return batch

    def _encode_example(self, example):
        document = OCRDocument.model_validate(example["ocr"])
        fields = ReceiptFields.model_validate(example["fields"])
        messages = messages_for(document)
        with Image.open(document.processed_image) as source:
            image = source.convert("RGB")
            if self.input_version == "v4":
                from .input_v4 import prepare_input

                messages, prompt, _ = prepare_input(
                    self.processor, document, image, self.max_context, self.max_new_tokens
                )
            else:
                prompt = encode(self.processor, messages, image, True)
            complete = encode(
                self.processor,
                messages
                + [
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": fields.model_dump_json()}],
                    }
                ],
                image,
                False,
            )
        if (
            max(complete["input_ids"].shape[1], prompt["input_ids"].shape[1] + self.max_new_tokens)
            > self.max_context
        ):
            if self.fit_ocr_context and document.lines:
                # Retain image and full target; trim middle OCR lines, keeping receipt ends.
                keep = len(document.lines) // 2
                head = (keep + 1) // 2
                tail = keep // 2
                logger.warning(
                    "Fit OCR context for %s: %d lines -> %d; image and target unchanged",
                    example["id"],
                    len(document.lines),
                    keep,
                )
                document.lines = document.lines[:head] + (document.lines[-tail:] if tail else [])
                return self._encode_example({**example, "ocr": document.model_dump()})
            raise ValueError(
                f"{example['id']}: training sample exceeds max_context; never truncate image tokens"
            )
        labels = mask_prompt(complete["input_ids"], prompt["input_ids"])
        return complete, labels

    def __call__(self, examples):
        if not examples:
            raise ValueError("Empty batch passed to ReceiptCollator")
        encoded_items = [self._encode_example(example) for example in examples]
        if len(encoded_items) == 1:
            complete, labels = encoded_items[0]
            complete["labels"] = labels
            return self._loss_window(complete)

        import torch

        tokenizer = getattr(self.processor, "tokenizer", None)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0
        max_len = max(item["input_ids"].shape[1] for item, _ in encoded_items)

        def pad_right(tensor, value: int):
            pad_width = max_len - tensor.shape[1]
            if pad_width == 0:
                return tensor
            pad = torch.full((tensor.shape[0], pad_width), value, dtype=tensor.dtype)
            return torch.cat([tensor, pad], dim=1)

        batch = {
            "input_ids": torch.cat(
                [pad_right(item["input_ids"], pad_id) for item, _ in encoded_items], dim=0
            ),
            "attention_mask": torch.cat(
                [pad_right(item["attention_mask"], 0) for item, _ in encoded_items], dim=0
            ),
            "labels": torch.cat([pad_right(labels, -100) for _, labels in encoded_items], dim=0),
        }
        for key in encoded_items[0][0]:
            if key not in batch:
                batch[key] = torch.cat([item[key] for item, _ in encoded_items], dim=0)
        return self._loss_window(batch)


def filter_by_context(rows: list[dict], collator: ReceiptCollator) -> tuple[list[dict], list[str]]:
    kept, skipped = [], []
    for row in rows:
        try:
            collator._encode_example(row)
            kept.append(row)
        except ValueError as error:
            if "training sample exceeds max_context" not in str(error):
                raise
            skipped.append(row["id"])
    return kept, skipped


def train(
    train_path: Path,
    validation_path: Path | None,
    output: Path,
    config: dict,
    max_steps: int = -1,
    resume: str | None = None,
):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        BitsAndBytesConfig,
        Qwen3VLForConditionalGeneration,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA training requires CUDA; select Kaggle GPU T4 x2")
    if output.exists() and any(output.iterdir()) and resume is None:
        raise ValueError("Training output is nonempty; choose a fresh directory or --resume")
    train_rows = read_jsonl(train_path)
    validation_rows = read_jsonl(validation_path) if validation_path else []
    if validation_rows:
        assert_disjoint(train_rows, validation_rows)
    for row in train_rows + validation_rows:
        document = OCRDocument.model_validate(row["ocr"])
        if row["image_sha256"] != document.image_sha256:
            raise ValueError(f"OCR cache does not belong to {row['id']}")
        if not Path(document.processed_image).is_file():
            raise FileNotFoundError(document.processed_image)
        ReceiptFields.model_validate(row["fields"])
    set_seed(config.get("seed", 42))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    logger.info(
        "Training rank=%s world_size=%s device=%s",
        local_rank,
        os.environ.get("WORLD_SIZE", "1"),
        torch.cuda.get_device_name(local_rank),
    )
    model_id, revision = config.get("model_id", MODEL_ID), config.get("revision", MODEL_REVISION)
    max_pixels, max_context = config.get("max_pixels", 589824), config.get("max_context", 4096)
    max_new_tokens = config.get("max_new_tokens", 512)
    quantize = config.get("quantize", False)
    processor = load_processor(model_id, revision, max_pixels)
    collator = ReceiptCollator(
        processor,
        max_context,
        max_new_tokens,
        assistant_only_logits=config.get("assistant_only_logits", False),
        fit_ocr_context=config.get("fit_ocr_context", False),
        input_version=config.get("input_version", "v1"),
    )
    skipped_train, skipped_val = [], []
    if config.get("filter_overlength", True):
        train_rows, skipped_train = filter_by_context(train_rows, collator)
        validation_rows, skipped_val = filter_by_context(validation_rows, collator)
        if local_rank == 0 and (skipped_train or skipped_val):
            logger.warning(
                "Filtered over-length samples (max_context=%s): train=%s, validation=%s",
                max_context,
                len(skipped_train),
                len(skipped_val),
            )
    load_kwargs = {
        "revision": revision,
        "dtype": torch.float16,
        "device_map": {"": local_rank},
        "attn_implementation": "sdpa",
    }
    if quantize:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    model.config.use_cache = False
    if quantize:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGETS,
        ),
    )
    model.print_trainable_parameters()
    if not train_rows or (validation_path is not None and not validation_rows):
        raise ValueError("No training or validation samples remain after context filtering")
    per_device_train_bs = config.get("per_device_train_batch_size", 2)
    per_device_eval_bs = config.get("per_device_eval_batch_size", per_device_train_bs)
    grad_accum = config.get("gradient_accumulation_steps", 4)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    arguments = TrainingArguments(
        output_dir=str(output),
        per_device_train_batch_size=per_device_train_bs,
        per_device_eval_batch_size=per_device_eval_bs,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=config.get("epochs", 3),
        max_steps=max_steps,
        learning_rate=config.get("learning_rate", 2e-4),
        warmup_ratio=config.get("warmup_ratio", 0.05),
        max_grad_norm=config.get("max_grad_norm", 1.0),
        lr_scheduler_type="cosine",
        fp16=True,
        bf16=False,
        optim="adamw_torch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch" if validation_rows else "no",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=bool(validation_rows),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=5,
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        dataloader_num_workers=config.get("dataloader_num_workers", 1),
        dataloader_persistent_workers=config.get("dataloader_num_workers", 1) > 0,
        dataloader_pin_memory=True,
        seed=config.get("seed", 42),
        label_names=["labels"],
        prediction_loss_only=True,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_rows,
        eval_dataset=validation_rows or None,
        data_collator=collator,
    )
    memory_gate = []
    if config.get("memory_preflight", False) and config.get("input_version") == "v4":
        from .memory_check import check_memory

        memory_gate = check_memory(model, collator, train_rows, config, local_rank)
        processor = collator.processor
        max_pixels = config["max_pixels"]
    elif config.get("memory_preflight", False):
        # Exercise the longest fitted input before spending hours in the full run.
        longest = max(
            train_rows,
            key=lambda row: collator._encode_example(row)[0]["input_ids"].shape[1],
        )
        batch = collator([longest])
        tokens = batch["input_ids"].shape[1]
        batch = {
            key: value.to(model.device) if hasattr(value, "to") else value
            for key, value in batch.items()
        }
        torch.cuda.reset_peak_memory_stats(local_rank)
        with torch.random.fork_rng(devices=[local_rank]):
            model.train()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Memory preflight produced non-finite loss")
            loss.backward()
            torch.cuda.synchronize(local_rank)
        logger.info(
            "MEMORY_PREFLIGHT_PASSED rank=%s sample=%s tokens=%s peak_allocated_MiB=%.1f",
            local_rank,
            longest["id"],
            tokens,
            torch.cuda.max_memory_allocated(local_rank) / 2**20,
        )
        model.zero_grad(set_to_none=True)
        del batch, loss
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(local_rank)
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(output / "adapter"))
    memory = {
        "rank": local_rank,
        "peak_allocated_MiB": torch.cuda.max_memory_allocated(local_rank) / 2**20,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved(local_rank) / 2**20,
        "preflight": memory_gate,
    }
    memories = [None] * world_size
    if torch.distributed.is_initialized():
        torch.distributed.all_gather_object(memories, memory)
    else:
        memories = [memory]
    if trainer.is_world_process_zero():
        processor.save_pretrained(output / "adapter")
        write_json(
            output / "adapter" / "training_metadata.json",
            {
                "gpu_memory": memories,
                "trained_records": len(train_rows),
                "model_id": model_id,
                "revision": revision,
                "prompt_version": (
                    "mcocr-compact-grounded-v4"
                    if config.get("input_version") == "v4"
                    else PROMPT_VERSION
                ),
                "max_pixels": max_pixels,
                "quantize": quantize,
                "per_device_train_batch_size": per_device_train_bs,
                "per_device_eval_batch_size": per_device_eval_bs,
                "gradient_accumulation_steps": grad_accum,
                "effective_batch_size": per_device_train_bs * world_size * grad_accum,
                "filtered_overlength": {"train": skipped_train, "validation": skipped_val},
                "config": config,
                "train_sha256": sha256(train_path),
                "validation_sha256": sha256(validation_path) if validation_path else None,
                "world_size": world_size,
                "best_checkpoint": trainer.state.best_model_checkpoint,
                "split_membership": {
                    "train": [
                        {key: row[key] for key in ("id", "group", "image_sha256")}
                        for row in train_rows
                    ],
                    "validation": [
                        {key: row[key] for key in ("id", "group", "image_sha256")}
                        for row in validation_rows
                    ],
                },
                "warning": (
                    "Validation loss selects checkpoint"
                    if validation_rows
                    else "Final epoch adapter; no validation selection"
                )
                + "; test labels never enter training",
            },
        )

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def main():
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/kaggle_t4.json"))
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--resume")
    args = parser.parse_args()
    train(
        args.train,
        args.validation,
        args.output,
        json.loads(args.config.read_text()),
        args.max_steps,
        args.resume,
    )


if __name__ == "__main__":
    main()
