import csv
import random

import numpy as np
import pytest
from PIL import Image

from receipt_ie.data import assert_disjoint, parse_annotation, prepare
from receipt_ie.io import read_jsonl


def test_official_annotation_example():
    # Official warm-up example has three labeled fields and five polygons, but anno_num=50.
    row = {
        "anno_texts": "MINIMART ANAN|||Chợ Sủi Phú Thị Gia Lâm|||09/08/2020-09:26",
        "anno_labels": "SELLER|||ADDRESS|||TIMESTAMPS",
        "anno_num": "50",
        "anno_polygons": "[{'category_id': 15, 'segmentation': [[0,0,10,0,10,8,0,8]]}]",
    }
    parsed = parse_annotation(row)
    assert parsed["fields"]["SELLER_ADDRESS"] == "Chợ Sủi Phú Thị Gia Lâm"
    assert parsed["fields"]["TOTAL_COST"] is None
    assert len(parsed["polygons"]) == 1


def test_labels_and_repeated_fields():
    assert (
        parse_annotation({"anno_labels": "TOTAL_TOTAL_COST", "anno_texts": "100.000"})["fields"][
            "TOTAL_COST"
        ]
        == "100.000"
    )
    assert parse_annotation(
        {
            "anno_labels": "ADDRESS|||ADDRESS|||TOTAL_COST",
            "anno_texts": "12 Trần Phú|||Hà Nội|||150.000đ",
        }
    )["fields"] == {
        "SELLER": None,
        "SELLER_ADDRESS": "12 Trần Phú\nHà Nội",
        "TIMESTAMP": None,
        "TOTAL_COST": "150.000đ",
    }
    for row in (
        {"anno_texts": "template"},
        {"anno_labels": "BOGUS", "anno_texts": "x"},
        {"anno_labels": "SELLER", "anno_texts": "x|||y"},
    ):
        with pytest.raises(ValueError):
            parse_annotation(row)


def test_group_split_and_reproducibility(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    rows = []
    for i in range(15):
        rng = np.random.default_rng(i)
        Image.fromarray(rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)).save(images / f"{i}.png")
        rows.append(
            {
                "img_id": f"{i}.png",
                "anno_labels": "SELLER|||ADDRESS",
                "anno_texts": f"Shop {i // 3}|||Street {i // 3}",
            }
        )
    csv_path = tmp_path / "labels.csv"
    with csv_path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    first, second = tmp_path / "first", tmp_path / "second"
    report = prepare([csv_path], images, first)
    assert report["groups"] == 5
    splits = [read_jsonl(first / f"{s}.jsonl") for s in ("train", "validation", "test")]
    assert_disjoint(*splits)
    random.shuffle(rows)
    with csv_path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    prepare([csv_path], images, second)
    assert (first / "train.jsonl").read_bytes() == (second / "train.jsonl").read_bytes()
    with pytest.raises(ValueError, match="empty"):
        prepare([csv_path], images, first)


def test_overlap_rejected():
    record = {"id": "a", "group": "shop", "image_sha256": "hash"}
    with pytest.raises(ValueError, match="leakage"):
        assert_disjoint([record], [record])


def test_train_test_group_split_and_normalization(tmp_path):
    from receipt_ie.data import normalize_ground_truth

    assert normalize_ground_truth(
        {"SELLER_ADDRESS": " 12   Trần Phú\n Hà Nội ", "TOTAL_COST": "Tổng tiền:\n  150.000đ "}
    ) == {"SELLER_ADDRESS": "12 Trần Phú\nHà Nội", "TOTAL_COST": "Tổng tiền:\n150.000đ"}
    images = tmp_path / "images"
    images.mkdir()
    rows = []
    for i in range(10):
        rng = np.random.default_rng(i + 100)
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(images / f"{i}.png")
        rows.append(
            {
                "img_id": f"{i}.png",
                "anno_labels": "SELLER|||ADDRESS|||TOTAL_COST",
                "anno_texts": f"Shop {i // 2}|||Address {i // 2}|||Tổng tiền  100.000",
            }
        )
    source = tmp_path / "source.csv"
    with source.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = prepare(
        [source], images, tmp_path / "a", seed=42, val_ratio=0, test_ratio=0.3, normalize_truth=True
    )
    train, test = [read_jsonl(tmp_path / "a" / f"{name}.jsonl") for name in ("train", "test")]
    assert_disjoint(train, test)
    assert sum(report["counts"].values()) == 10
    assert abs(len(test) - 3) == 1  # Whole groups of two cannot make exactly 30%.
    assert "validation" not in report["counts"]
    assert train[0]["raw_fields"]["TOTAL_COST"] == "Tổng tiền  100.000"
    assert train[0]["fields"]["TOTAL_COST"] == "Tổng tiền 100.000"
    prepare(
        [source], images, tmp_path / "b", seed=42, val_ratio=0, test_ratio=0.3, normalize_truth=True
    )
    assert read_jsonl(tmp_path / "b/test.jsonl") == test
