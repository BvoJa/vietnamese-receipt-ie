import json

import pytest

from receipt_ie.evaluation import assert_held_out, edit_distance, evaluate, score_predictions
from receipt_ie.io import sha256, write_json, write_jsonl


def test_metrics_count_invalid_json_and_failed_documents():
    truth_fields = {"SELLER": "A", "SELLER_ADDRESS": None, "TIMESTAMP": None, "TOTAL_COST": "100"}
    truth = [{"id": "1", "fields": truth_fields}, {"id": "2", "fields": truth_fields}]
    predictions = [
        {"id": "1", "raw_output": json.dumps(truth_fields), "latency_ms": {"total": 20}},
        {"id": "2", "raw_output": "bad JSON", "inference_error": "failed"},
    ]
    report, details = score_predictions(truth, predictions)
    assert report["json_validity"] == 0.5
    assert report["inference_failure_rate"] == 0.5
    assert report["document_exact_match"] == 0.5
    assert all(value == 0.5 for value in report["field_exact_match"].values())
    assert report["cer_micro"] == 0.5
    assert report["latency_ms"]["measured_documents"] == 1
    assert len(details) == 2


def test_bad_ids_and_empty_test():
    with pytest.raises(ValueError, match="empty"):
        score_predictions([], [])
    with pytest.raises(ValueError, match="IDs"):
        score_predictions([{"id": "a", "fields": {}}], [])


def test_cer_and_raw_money_scoring():
    assert edit_distance("hóa đơn", "hoa don") == 3
    fields = {"SELLER": None, "SELLER_ADDRESS": None, "TIMESTAMP": None, "TOTAL_COST": "10.000"}
    prediction = {**fields, "TOTAL_COST": "10000"}
    report, _ = score_predictions(
        [{"id": "1", "fields": fields}], [{"id": "1", "raw_output": json.dumps(prediction)}]
    )
    assert report["field_exact_match"]["TOTAL_COST"] == 0


def test_adapter_rejects_training_or_validation_receipts(tmp_path):
    train = {"id": "train", "group": "seller-a", "image_sha256": "a"}
    validation = {"id": "validation", "group": "seller-b", "image_sha256": "b"}
    test = {"id": "test", "group": "seller-c", "image_sha256": "c"}
    write_json(
        tmp_path / "training_metadata.json",
        {"split_membership": {"train": [train], "validation": [validation]}},
    )
    assert_held_out([test], str(tmp_path))
    with pytest.raises(ValueError, match="leakage"):
        assert_held_out([train], str(tmp_path))
    with pytest.raises(ValueError, match="leakage"):
        assert_held_out([{**test, "group": "seller-b"}], str(tmp_path))


def test_no_metrics_when_infrastructure_is_unavailable(tmp_path):
    from types import SimpleNamespace

    class BrokenPipeline:
        extractor = SimpleNamespace(adapter=None)

        def extract(self, path):
            raise RuntimeError("CUDA missing")

    image = tmp_path / "image.png"
    image.write_bytes(b"test fixture")
    manifest = tmp_path / "test.jsonl"
    write_jsonl(
        manifest,
        [
            {
                "id": "test",
                "image": str(image),
                "image_sha256": sha256(image),
                "fields": dict.fromkeys(("SELLER", "SELLER_ADDRESS", "TIMESTAMP", "TOTAL_COST")),
            }
        ],
    )
    output = tmp_path / "evaluation"
    with pytest.raises(RuntimeError, match="CUDA missing"):
        evaluate(manifest, BrokenPipeline(), output)
    with pytest.raises(RuntimeError, match="no metrics"):
        evaluate(manifest, BrokenPipeline(), output, warmup=False)
    assert not (output / "metrics.json").exists()


def test_partial_predictions_survive_interruption(tmp_path):
    from types import SimpleNamespace

    from receipt_ie.io import read_jsonl

    image = tmp_path / "image.png"
    image.write_bytes(b"fixture")
    fields = dict.fromkeys(("SELLER", "SELLER_ADDRESS", "TIMESTAMP", "TOTAL_COST"))
    manifest = tmp_path / "test.jsonl"
    write_jsonl(
        manifest,
        [
            {"id": str(i), "image": str(image), "image_sha256": sha256(image), "fields": fields}
            for i in range(2)
        ],
    )

    class Interrupted:
        extractor = SimpleNamespace(adapter=None)
        calls = 0

        def extract(self, path):
            self.calls += 1
            if self.calls == 2:
                assert [p["id"] for p in read_jsonl(output / "predictions.jsonl")] == ["0"]
                raise KeyboardInterrupt
            return SimpleNamespace(model_dump=lambda **kw: {"raw_output": json.dumps(fields)})

    output = tmp_path / "output"
    with pytest.raises(KeyboardInterrupt):
        evaluate(manifest, Interrupted(), output, warmup=False)
    assert [p["id"] for p in read_jsonl(output / "predictions.jsonl")] == ["0"]
    assert not (output / "metrics.json").exists()


def test_train_test_adapter_rejects_leakage_without_validation(tmp_path):
    from receipt_ie.evaluation import assert_held_out
    from receipt_ie.io import write_json

    train = {"id": "train", "group": "a", "image_sha256": "aaa"}
    test = {"id": "test", "group": "b", "image_sha256": "bbb"}
    write_json(
        tmp_path / "training_metadata.json",
        {"split_membership": {"train": [train], "validation": []}},
    )
    assert_held_out([test], str(tmp_path))
    with pytest.raises(ValueError, match="leakage"):
        assert_held_out([train], str(tmp_path))
