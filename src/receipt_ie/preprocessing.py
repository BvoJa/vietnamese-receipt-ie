"""Conservative image preparation; all downstream boxes use the processed image."""

import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MAX_PIXELS = 24_000_000
PREPROCESS_VERSION = "pil-crop-projection-v1"


def load_image(path: str | Path) -> Image.Image:
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError(f"Image exceeds {MAX_PIXELS} pixels")
            if image.width < 32 or image.height < 32:
                raise ValueError("Image must be at least 32x32 pixels")
            image = ImageOps.exif_transpose(image)
            if image.mode == "RGBA":
                canvas = Image.new("RGBA", image.size, "white")
                image = Image.alpha_composite(canvas, image)
            return image.convert("RGB")


def crop_paper(image: Image.Image) -> tuple[Image.Image, list[int]]:
    gray = np.asarray(image.convert("L"))
    white = gray > 180
    rows = np.flatnonzero(white.mean(axis=1) > 0.45)
    cols = np.flatnonzero(white.mean(axis=0) > 0.45)
    full = [0, 0, image.width, image.height]
    if not len(rows) or not len(cols):
        return image, full
    margin = max(8, round(min(image.size) * 0.03))
    box = [
        max(0, int(cols[0]) - margin),
        max(0, int(rows[0]) - margin),
        min(image.width, int(cols[-1]) + margin + 1),
        min(image.height, int(rows[-1]) + margin + 1),
    ]
    area = (box[2] - box[0]) * (box[3] - box[1]) / (image.width * image.height)
    # shortcut: rectangular bright-paper crop only; use a document detector for complex backgrounds.
    if area < 0.55 or area > 0.98:
        return image, full
    outside = np.ones(gray.shape, dtype=bool)
    outside[box[1] : box[3], box[0] : box[2]] = False
    if np.median(gray[outside]) > 110:
        return image, full
    return image.crop(box), box


def deskew(image: Image.Image) -> tuple[Image.Image, float]:
    small = image.convert("L")
    small.thumbnail((600, 900))
    ink = Image.fromarray((np.asarray(small) < 130).astype("uint8") * 255)

    def score(angle):
        rotated = ink.rotate(angle, resample=Image.Resampling.NEAREST, expand=True, fillcolor=0)
        projection = np.asarray(rotated, dtype=np.float32).sum(axis=1)
        return float(np.square(np.diff(projection)).sum())

    base = score(0)
    if base <= 0:
        return image, 0.0
    angles = np.arange(-7.0, 7.01, 0.5)
    scores = [score(float(angle)) for angle in angles]
    best = int(np.argmax(scores))
    angle = float(angles[best])
    if scores[best] < base * 1.2 or abs(angle) == 7 or angle == 0:
        return image, 0.0
    return image.rotate(
        angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white"
    ), angle


def preprocess(path: str | Path) -> tuple[Image.Image, dict]:
    image = load_image(path)
    original = list(image.size)
    image, crop = crop_paper(image)
    image, angle = deskew(image)
    scale = min(2.0, max(1.0, 800 / min(image.size)))
    scale = min(scale, 2400 / max(image.size))
    if abs(scale - 1) > 0.01:
        image = image.resize(
            (round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS
        )
    return image, {
        "version": PREPROCESS_VERSION,
        "original_size_exif_corrected": original,
        "crop_xyxy": crop,
        "deskew_degrees": angle,
        "resize_scale": scale,
        "coordinate_space": "processed_image",
        "warnings": (
            ["Low-resolution input; resizing cannot recover missing characters"]
            if min(original) < 500
            else []
        ),
    }
