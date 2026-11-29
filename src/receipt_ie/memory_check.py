"""Training-only GPU gate with a fixed lower-resolution fallback."""

import logging

from .vlm import load_processor

logger = logging.getLogger(__name__)


def backward_probe(model, batch, device):
    import torch

    batch = {
        key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()
    }
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(**batch).loss
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite preflight loss")
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not gradients or not any(g.abs().sum() > 0 for g in gradients):
        raise RuntimeError("No LoRA gradient update signal")
    if not all(torch.isfinite(g).all() for g in gradients):
        raise RuntimeError("Non-finite LoRA gradient")
    torch.cuda.synchronize(device)


def check_memory(model, collator, rows, config, rank):
    import torch

    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name or "visual" in name for name, _ in trainable):
        raise RuntimeError("Only language attention LoRA parameters may train")
    attempts = []
    while True:
        # Audit all training records: no label-based selection of OCR lines and no dropped targets.
        lengths = [(collator._encode_example(row)[0]["input_ids"].shape[1], row) for row in rows]
        longest = sorted(lengths, key=lambda item: (-item[0], item[1]["id"]))[
            : config.get("memory_preflight_samples", 4)
        ]
        torch.cuda.reset_peak_memory_stats(rank)
        failed = False
        probes = []
        with torch.random.fork_rng(devices=[rank]):
            model.train()
            for length, row in longest:
                try:
                    backward_probe(model, collator([row]), model.device)
                    probes.append({"id": row["id"], "tokens": length})
                except torch.OutOfMemoryError:
                    failed = True
                    logger.warning(
                        "OOM in memory gate rank=%d pixels=%d", rank, config["max_pixels"]
                    )
                    break
                finally:
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
        flag = torch.tensor(int(failed), device=model.device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        attempts.append(
            {
                "pixels": config["max_pixels"],
                "failed": bool(flag.item()),
                "probes": probes,
                "peak_allocated_MiB": torch.cuda.max_memory_allocated(rank) / 2**20,
            }
        )
        if not flag.item():
            logger.info("MEMORY_PREFLIGHT_PASSED rank=%d %s", rank, attempts[-1])
            return attempts
        fallback = config.get("pixel_fallback", config["max_pixels"])
        if config["max_pixels"] <= fallback:
            raise RuntimeError(
                "GPU memory gate failed at fallback resolution; full training not started"
            )
        config["max_pixels"] = fallback
        collator.processor = load_processor(config["model_id"], config["revision"], fallback)
