"""Bounded image/OCR input shared verbatim by V4 training and inference."""

import re
import unicodedata

from .vlm import SYSTEM_PROMPT, encode

PROMPT_VERSION = "mcocr-compact-grounded-v4"


def normalized_box(line, document):
    xs, ys = zip(*line.polygon, strict=True)
    return [
        max(0, min(1000, round(value / scale * 1000)))
        for value, scale in zip(
            (min(xs), min(ys), max(xs), max(ys)),
            (document.width, document.height, document.width, document.height),
            strict=True,
        )
    ]


def messages_for(document, lines):
    text = "\n".join(
        f"[{line.id}]({','.join(map(str, normalized_box(line, document)))}) {line.text}"
        for line in lines
    )
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT
                    + "\nQuy ước MC-OCR: TOTAL_COST chép cả nhãn tổng thanh toán và số tiền thuộc cụm đó, không chỉ số tiền. SELLER_ADDRESS chép đủ các dòng thuộc khối địa chỉ, kể cả thông tin liên hệ nếu nằm trong khối. Không tự sửa chính tả. Nối dòng bằng \\n theo thứ tự đọc.",
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": "OCR: [id](x1,y1,x2,y2), tọa độ 0–1000.\n<ocr_data>\n"
                    + text
                    + "\n</ocr_data>",
                },
            ],
        },
    ]


def priority_order(document):
    priorities = []
    for index, line in enumerate(document.lines):
        text = unicodedata.normalize("NFD", line.text.casefold()).replace("đ", "d")
        text = "".join(c for c in text if not unicodedata.combining(c))
        y = normalized_box(line, document)[1] / 1000
        keyword = bool(
            re.search(
                r"tong|thanh toan|total|amount|dia chi|\bdc\b|address|tel|ngay|date|time|vat", text
            )
        )
        priorities.append(8 * keyword + 3 * (y < 0.25) + 2 * (y > 0.7))
    # Neighbours preserve multiline addresses and amounts printed below their labels.
    scores = [
        max(priorities[max(0, i - 2) : i + 3], default=0) + priorities[i]
        for i in range(len(priorities))
    ]
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def prepare_input(processor, document, image, max_context, max_new_tokens):
    """Select OCR without labels; reserve the same answer budget in both paths."""
    lines = document.lines
    messages = messages_for(document, lines)
    inputs = encode(processor, messages, image, True)
    if inputs["input_ids"].shape[1] + max_new_tokens > max_context:
        priority = priority_order(document)
        low, high, best = 0, len(lines), None
        while low <= high:
            count = (low + high) // 2
            selected = sorted(priority[:count])
            candidate = messages_for(document, [lines[i] for i in selected])
            encoded = encode(processor, candidate, image, True)
            if encoded["input_ids"].shape[1] + max_new_tokens <= max_context:
                best = (candidate, encoded, selected)
                low = count + 1
            else:
                high = count - 1
        if best is None:
            raise ValueError("Image and system prompt exceed context; visual tokens are never cut")
        messages, inputs, selected = best
    else:
        selected = list(range(len(lines)))
    audit = {
        "prompt_tokens": inputs["input_ids"].shape[1],
        "selected_line_ids": [lines[i].id for i in selected],
        "omitted_line_ids": [line.id for i, line in enumerate(lines) if i not in set(selected)],
        "max_context": max_context,
        "max_new_tokens": max_new_tokens,
    }
    return messages, inputs, audit
