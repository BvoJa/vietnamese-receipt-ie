"""Run real PaddleOCR on synthetic Vietnamese receipts, without claiming dataset scores."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from receipt_ie.io import write_json
from receipt_ie.ocr import PaddleOCREngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", default="DejaVuSans.ttf")
    parser.add_argument("--output", type=Path, default=Path("artifacts/smoke/ocr"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (650, 900), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(args.font, 24)
    for i, text in enumerate(
        [
            "CỬA HÀNG AN NHIÊN",
            "12 Trần Phú, Hà Nội",
            "Ngày: 25/11/2026 12:30",
            "Sữa tươi       35.000",
            "Bánh mì        15.000",
            "TỔNG THANH TOÁN: 50.000 VND",
        ]
    ):
        draw.text((40, 50 + i * 100), text, font=font, fill="black")
    engine = PaddleOCREngine(args.output / "cache")
    outcomes = []
    for angle in (0, 90, 180):
        path = args.output / f"receipt_{angle}.png"
        image.rotate(angle, expand=True, fillcolor="white").save(path)
        document = engine.run(path)
        assert document.lines, f"No OCR lines for {angle} degree synthetic input"
        assert engine.run(path) == document, "Cached result differs"
        outcomes.append(
            {
                "input_rotation_ccw": angle,
                "lines": len(document.lines),
                "reported_orientation": document.preprocessing["orientation_degrees"],
                "processed_size": [document.width, document.height],
            }
        )
    write_json(
        args.output / "check.json",
        {"synthetic_only": True, "engine": engine.signature(), "results": outcomes},
    )
    print(outcomes)


if __name__ == "__main__":
    main()
