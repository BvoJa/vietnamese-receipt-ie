"""Inference helpers for VieSVTR (single text-line image -> text).

Two backends share the same preprocessing and greedy CTC decoding:

    from viesvtr.infer import OnnxRecognizer, TorchRecognizer
    rec = OnnxRecognizer("weights/viesvtr_v7.onnx")          # needs onnxruntime
    rec = TorchRecognizer("weights/viesvtr_v7.safetensors")    # needs torch (+ safetensors)
    rec = from_pretrained("ngocthua830/viesvtr")              # download from the Hugging Face Hub
    text, conf = rec("line.jpg")

Input must be ONE cropped text line (any width, any height). Full pages need a line detector first.
"""
import math

import numpy as np

from .charset import Charset

HEIGHT, W_STRIDE, W_MIN, W_MAX = 64, 4, 32, 1600


def target_width(w, h, height=HEIGHT):
    nw = int(math.ceil(height * float(w) / float(h)))
    nw = int(math.ceil(nw / W_STRIDE) * W_STRIDE)
    return max(W_MIN, min(nw, W_MAX))


def load_rgb(img):
    """Path, PIL image, or HxWx3 uint8 RGB numpy array -> RGB uint8 array."""
    if isinstance(img, np.ndarray):
        return img if img.ndim == 3 else np.stack([img] * 3, -1)
    from PIL import Image
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    return np.asarray(img.convert("RGB"))


def preprocess(img):
    """RGB uint8 HxWx3 -> float32 1x3x64xW in [-1, 1] (same as training)."""
    rgb = load_rgb(img)
    h, w = rgb.shape[:2]
    tw = target_width(w, h)
    try:
        import cv2
        interp = cv2.INTER_AREA if h > HEIGHT else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (tw, HEIGHT), interpolation=interp)
    except ImportError:
        from PIL import Image
        rgb = np.asarray(Image.fromarray(rgb).resize((tw, HEIGHT), Image.BILINEAR))
    x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return (x - 0.5) / 0.5


_CS = Charset()


def decode(logits):
    """logits: T x V (numpy) -> (text, mean confidence over non-blank steps)."""
    e = np.exp(logits - logits.max(-1, keepdims=True))
    probs = e / e.sum(-1, keepdims=True)
    ids = probs.argmax(-1)
    conf = probs.max(-1)
    keep = ids != Charset.BLANK
    text = _CS.decode(_CS.ctc_greedy(ids.tolist()))
    return text, float(conf[keep].mean()) if keep.any() else 0.0


class OnnxRecognizer:
    def __init__(self, path, providers=None):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=providers or ["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def __call__(self, img):
        logits = self.sess.run(None, {self.inp: preprocess(img)})[0][0]
        return decode(logits)


class TorchRecognizer:
    def __init__(self, path, device="cpu"):
        import torch
        from .model import VieSVTR
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(path)
        else:
            state = torch.load(path, map_location="cpu")
        self.model = VieSVTR(len(_CS), 0, 0, height=HEIGHT)
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.device, self.torch = device, torch

    def __call__(self, img):
        with self.torch.no_grad():
            x = self.torch.from_numpy(preprocess(img)).to(self.device)
            logits = self.model(x)[0].float().cpu().numpy()
        return decode(logits)


def from_pretrained(repo_id="ngocthua830/viesvtr", backend="onnx", revision=None, **kwargs):
    """Download VieSVTR from the Hugging Face Hub and build a recognizer (backend "onnx" or "torch").

    The root config.json is fetched first: the Hub counts model downloads by requests to that file."""
    import json
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(repo_id, "config.json", revision=revision)) as f:
        files = json.load(f)["files"]
    if backend == "onnx":
        return OnnxRecognizer(hf_hub_download(repo_id, files["onnx"], revision=revision), **kwargs)
    if backend == "torch":
        return TorchRecognizer(hf_hub_download(repo_id, files["safetensors"], revision=revision), **kwargs)
    raise ValueError(f"backend must be 'onnx' or 'torch', got {backend!r}")
