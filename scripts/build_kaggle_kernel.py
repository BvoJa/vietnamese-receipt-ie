"""Bundle only project sources into a private, executable Kaggle GPU kernel."""

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/kaggle/kernel"))
    parser.add_argument("--owner", default="lhgbao")
    parser.add_argument("--config", type=Path, default=Path("configs/kaggle_baseline_4b.json"))
    parser.add_argument("--script", type=Path, default=Path("scripts/kaggle_baseline.py"))
    parser.add_argument("--slug", default="vietnamese-receipt-qwen3-vl-4b-baseline")
    parser.add_argument("--title", default="Vietnamese Receipt Qwen3 VL 4B Baseline")
    parser.add_argument("--baseline-output", default="/kaggle/working/baseline_4b")
    parser.add_argument("--reuse-v3-output", action="store_true")
    parser.add_argument("--gpu-ocr", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ocr-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config_rel = args.config.as_posix()
    script_rel = args.script.as_posix()
    bundle_paths = {
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "scripts/kaggle_baseline.py",
        script_rel,
        config_rel,
    }
    files = [root / name for name in sorted(bundle_paths)]
    files += sorted((root / "src/receipt_ie").rglob("*.py"))
    files += sorted((root / "src/receipt_ie/_vendor/viesvtr").glob("LICENSE"))
    files += sorted((root / "src/receipt_ie/_vendor/viesvtr").glob("PROVENANCE.json"))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root))
    payload = base64.b64encode(buffer.getvalue()).decode()
    bootstrap = (
        """import base64, io, os, subprocess, sys, zipfile
from pathlib import Path

project = Path("/kaggle/working/receipt-project")
project.mkdir(parents=True, exist_ok=True)
payload = PAYLOAD
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
    archive.extractall(project)
os.environ.update({"UV_CACHE_DIR": "/tmp/receipt-uv", "UV_PYTHON_INSTALL_DIR": "/tmp/receipt-python",
                   "UV_PROJECT_ENVIRONMENT": "/tmp/receipt-venv", "HF_HOME": "/tmp/receipt-hf",
                   "PADDLE_PDX_CACHE_HOME": "/tmp/receipt-paddlex", "UV_LINK_MODE": "copy",
                   "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1",
                   "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                   "PYTORCH_KERNEL_CACHE_PATH": "/tmp/receipt-torch-kernels"})
Path(os.environ["PYTORCH_KERNEL_CACHE_PATH"]).mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv==0.13.6"], check=True)
uv = [sys.executable, "-m", "uv"]
subprocess.run(uv + ["sync", "--frozen", "--python", "3.11", "--no-dev", "--extra", "ocr", "--extra", "vlm"],
               cwd=project, check=True)
GPU_OCR_SETUP
gpu_monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,name,utilization.gpu,memory.used", "--format=csv", "--loop=60"])
try:
    subprocess.run(["/tmp/receipt-venv/bin/python", SCRIPT_PATH, "--config", CONFIG_PATH, "--output", BASELINE_OUTPUT] + SMOKE_ARGS, cwd=project, check=True)
finally:
    gpu_monitor.terminate()
""".replace("PAYLOAD", repr(payload))
        .replace("SCRIPT_PATH", repr(script_rel))
        .replace("CONFIG_PATH", repr(config_rel))
        .replace("BASELINE_OUTPUT", repr(args.baseline_output))
    )
    gpu_setup = """subprocess.run(uv + ["venv", "--python", "3.11", "/tmp/receipt-paddle-venv"], check=True)
subprocess.run(uv + ["export", "--quiet", "--frozen", "--no-dev", "--extra", "ocr", "--extra", "viesvtr", "--no-emit-project", "--no-emit-package", "paddlepaddle", "--no-emit-package", "onnxruntime", "--output-file", "/tmp/receipt-ocr-requirements.txt"], cwd=project, check=True)
subprocess.run(uv + ["pip", "install", "--dry-run", "--python", "/tmp/receipt-paddle-venv/bin/python", "-r", "/tmp/receipt-ocr-requirements.txt", "onnxruntime-gpu==1.20.2"], check=True)
wheel = Path("/tmp/paddlepaddle_gpu-3.2.2-cp311-cp311-linux_x86_64.whl")
print("Downloading Paddle GPU from official origin (resumable, bounded to 660s)", flush=True)
subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--continue-at", "-", "--retry", "3", "--retry-delay", "2", "--connect-timeout", "20", "--max-time", "600", "--speed-time", "60", "--speed-limit", "65536", "--output", str(wheel), "https://paddle-whl.bj.bcebos.com/stable/cu126/paddlepaddle-gpu/" + wheel.name], check=True, timeout=660)
if wheel.stat().st_size != 1890471961:
    raise RuntimeError("Incomplete Paddle GPU wheel download")
with zipfile.ZipFile(wheel) as archive:
    if archive.testzip() is not None:
        raise RuntimeError("Corrupt Paddle GPU wheel download")
print("Paddle GPU wheel verified; installing isolated OCR environment", flush=True)
subprocess.run(uv + ["pip", "install", "--python", "/tmp/receipt-paddle-venv/bin/python", "-r", "/tmp/receipt-ocr-requirements.txt", str(wheel), "onnxruntime-gpu==1.20.2"], check=True)
subprocess.run(uv + ["pip", "install", "--python", "/tmp/receipt-paddle-venv/bin/python", "--no-deps", "."], cwd=project, check=True)
"""
    bootstrap = bootstrap.replace("GPU_OCR_SETUP", gpu_setup if args.gpu_ocr else "").replace(
        "SMOKE_ARGS",
        repr((["--smoke"] if args.smoke else []) + (["--ocr-only"] if args.ocr_only else [])),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run_baseline.py").write_text(bootstrap)
    metadata = {
        "id": f"{args.owner}/{args.slug}",
        "title": args.title,
        "code_file": "run_baseline.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": ["tuananh35/mc-ocr-2021"],
        "competition_sources": [],
        "kernel_sources": ["lhgbao/vietnamese-receipt-qwen3-vl-2b-lora-v4/3"]
        if args.reuse_v3_output
        else [],
        "model_sources": [],
    }
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Bundled {len(files)} source files; private kernel at {args.output}")


if __name__ == "__main__":
    main()
