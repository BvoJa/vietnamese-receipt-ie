"""Phase-oriented CLI; heavy model imports stay behind the relevant command."""

import argparse
import json
from pathlib import Path

from .io import read_jsonl, write_json
from .vlm import MODEL_ID, MODEL_REVISION


def build_pipeline(args):
    from .ocr import create_ocr_engine
    from .pipeline import ReceiptPipeline
    from .vlm import QwenExtractor

    return ReceiptPipeline(
        create_ocr_engine(args.cache, args.ocr_device, getattr(args, "ocr_backend", "paddle")),
        QwenExtractor(
            adapter=args.adapter,
            model_id=args.model_id,
            revision=args.revision or (MODEL_REVISION if args.model_id == MODEL_ID else "main"),
            max_pixels=args.max_pixels,
            max_context=args.max_context,
            max_new_tokens=args.max_new_tokens,
            quantize=args.quantize,
            input_version=getattr(args, "input_version", "v1"),
        ),
    )


def add_ocr(parser):
    parser.add_argument("--cache", type=Path, default=Path("artifacts/ocr"))
    parser.add_argument("--ocr-device", default="cpu")
    parser.add_argument("--ocr-backend", choices=["paddle", "viesvtr"], default="paddle")


def add_vlm(parser):
    add_ocr(parser)
    parser.add_argument("--adapter")
    parser.add_argument("--input-version", choices=["v1", "v4"], default="v1")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument(
        "--revision", help="Checkpoint commit; defaults to pinned 4B or main for other models"
    )
    parser.add_argument("--max-pixels", type=int, default=589824)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--quantize", action="store_true", help="Opt in to NF4 4-bit kernels")
    precision.add_argument("--no-quantize", dest="quantize", action="store_false")
    parser.set_defaults(quantize=False)


def main():
    parser = argparse.ArgumentParser(description="Vietnamese receipt OCR + Qwen3-VL extraction")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser(
        "prepare", help="Validate MC-OCR labels and group-disjoint split"
    )
    prepare_parser.add_argument("--csv", type=Path, nargs="+", required=True)
    prepare_parser.add_argument("--images", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--seed", type=int, default=42)
    ocr = commands.add_parser("ocr", help="Cache processed images, text and boxes")
    add_ocr(ocr)
    ocr.add_argument("--manifest", type=Path, required=True)
    ocr.add_argument("--output", type=Path, required=True)
    infer = commands.add_parser("infer")
    add_vlm(infer)
    infer.add_argument("image", type=Path)
    infer.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="Run inference on labeled test manifest")
    add_vlm(evaluate)
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--cold", action="store_true", help="Do not warm up before timing")
    score = commands.add_parser("score", help="Score saved raw predictions without models")
    score.add_argument("--truth", type=Path, required=True)
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare

        print(
            json.dumps(
                prepare(args.csv, args.images, args.output, args.seed), ensure_ascii=False, indent=2
            )
        )
    elif args.command == "ocr":
        from .ocr import cache_manifest, create_ocr_engine

        count = cache_manifest(
            args.manifest,
            args.output,
            create_ocr_engine(args.cache, args.ocr_device, getattr(args, "ocr_backend", "paddle")),
        )
        print(f"Cached {count} receipts")
    elif args.command == "infer":
        write_json(args.output, build_pipeline(args).extract(args.image).model_dump(mode="json"))
        print(args.output)
    elif args.command == "evaluate":
        from .evaluation import evaluate

        report = evaluate(args.manifest, build_pipeline(args), args.output, warmup=not args.cold)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.command == "score":
        from .evaluation import score_predictions
        from .io import write_jsonl

        report, details = score_predictions(read_jsonl(args.truth), read_jsonl(args.predictions))
        write_json(args.output / "metrics.json", report)
        write_jsonl(args.output / "errors.jsonl", details)
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
