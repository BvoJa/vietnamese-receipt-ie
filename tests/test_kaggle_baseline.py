import ast
import base64
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from receipt_ie.cli import add_vlm, build_pipeline
from receipt_ie.vlm import MODEL_ID, MODEL_REVISION, QwenExtractor


def test_fp16_default_and_explicit_quantization():
    import argparse

    parser = argparse.ArgumentParser()
    add_vlm(parser)
    assert not parser.parse_args([]).quantize
    assert parser.parse_args(["--quantize"]).quantize
    assert not parser.parse_args(["--no-quantize"]).quantize
    assert not QwenExtractor().quantize


def load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("model_id", "revision", "expected"),
    [
        (MODEL_ID, None, MODEL_REVISION),
        ("Qwen/Qwen3-VL-2B-Instruct", "pinned-2b", "pinned-2b"),
        ("Qwen/Qwen3-VL-2B-Instruct", None, "main"),
    ],
)
def test_model_revision_not_shared_between_sizes(monkeypatch, model_id, revision, expected):
    class Extractor:
        def __init__(self, **kwargs):
            self.options = kwargs

    monkeypatch.setattr("receipt_ie.vlm.QwenExtractor", Extractor)
    monkeypatch.setattr("receipt_ie.ocr.PaddleOCREngine", lambda *args: None)
    args = SimpleNamespace(
        cache="cache",
        ocr_device="cpu",
        model_id=model_id,
        revision=revision,
        adapter=None,
        max_pixels=589824,
        max_context=4096,
        max_new_tokens=512,
        quantize=False,
    )
    pipeline = build_pipeline(args)
    assert pipeline.extractor.options["model_id"] == model_id
    assert pipeline.extractor.options["revision"] == expected


def test_private_kernel_contains_only_project_sources(tmp_path, monkeypatch):
    builder = load_script("build_kaggle_kernel")
    monkeypatch.setattr("sys.argv", ["builder", "--output", str(tmp_path)])
    builder.main()
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert metadata["is_private"] is True
    assert metadata["dataset_sources"] == ["tuananh35/mc-ocr-2021"]
    tree = ast.parse((tmp_path / "run_baseline.py").read_text())
    assignment = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "payload" for t in n.targets)
    )
    with ZipFile(io.BytesIO(base64.b64decode(ast.literal_eval(assignment.value)))) as archive:
        names = archive.namelist()
    assert "src/receipt_ie/pipeline.py" in names
    assert not any(name.startswith(("artifacts/", ".aws/", ".env", "data/")) for name in names)


def test_original_csv_and_image_discovery(tmp_path):
    runner = load_script("kaggle_baseline")
    folder = tmp_path / "mcocr_train_data"
    images = folder / "train_images"
    images.mkdir(parents=True)
    csv = folder / "mcocr_train_df.csv"
    csv.write_text("img_id,anno_texts,anno_labels\na.png,Shop A,SELLER\n")
    (images / "a.png").write_bytes(b"image fixture")
    assert runner.find_training_data(tmp_path) == (csv, images)


def test_two_gpu_smoke_bundle_is_executable(tmp_path, monkeypatch):
    builder = load_script("build_kaggle_kernel")
    monkeypatch.setattr(
        "sys.argv",
        [
            "builder",
            "--output",
            str(tmp_path),
            "--gpu-ocr",
            "--smoke",
            "--script",
            "scripts/kaggle_train.py",
            "--config",
            "configs/kaggle_train_2b.json",
        ],
    )
    builder.main()
    source = (tmp_path / "run_baseline.py").read_text()
    compile(source, "bootstrap", "exec")
    assert '"--no-emit-package", "paddlepaddle"' in source
    assert "paddlepaddle_gpu-3.2.2-cp311-cp311-linux_x86_64.whl" in source
    assert "https://paddle-whl.bj.bcebos.com/stable/cu126/paddlepaddle-gpu/" in source
    assert "paddle-whl.cdn.bcebos.com" not in source
    assert '"--continue-at", "-"' in source
    assert "timeout=660" in source
    assert "onnxruntime-gpu==1.20.2" in source
    assert '"--dry-run"' in source
    assert "archive.testzip()" in source
    assert "+ ['--smoke']" in source
    config = json.loads((Path(__file__).parents[1] / "configs/kaggle_train_2b.json").read_text())
    assert config["model_id"] == "Qwen/Qwen3-VL-2B-Instruct"
    assert not config["quantize"]
    assert config["max_context"] == 4096
    assert config["memory_preflight"]
    assert config["fit_ocr_context"] and not config["filter_overlength"]
    assert "expandable_segments:True" in source
    assert config["per_device_train_batch_size"] * 2 * config["gradient_accumulation_steps"] == 16


def test_curate_excludes_all_conflicting_images_and_deduplicates(tmp_path):
    runner = load_script("kaggle_baseline")
    rows = []
    for name, content, label in [
        ("a.png", b"same", "A"),
        ("b.png", b"same", "B"),
        ("c.png", b"equal", "C"),
        ("d.png", b"equal", "C"),
        ("e.png", b"unique", "E"),
    ]:
        (tmp_path / name).write_bytes(content)
        rows.append({"img_id": name, "anno_labels": "SELLER", "anno_texts": label})
    rows.append({"img_id": "empty.png", "anno_labels": "", "anno_texts": ""})
    eligible, excluded = runner.curate_rows(rows, tmp_path)
    assert [row["img_id"] for row in eligible] == ["c.png", "e.png"]
    assert {row["id"] for row in excluded} == {"a.png", "b.png", "d.png", "empty.png"}
    assert all(
        "entire hash group" in row["reason"] for row in excluded if row["id"] in {"a.png", "b.png"}
    )
