"""SQLite keeps immutable model responses and versioned, human corrections."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from .schema import ExtractionResult, ReceiptFields


class RevisionConflict(ValueError):
    pass


class ReceiptStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS receipts (
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    result_json TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS corrections (
                    receipt_id TEXT NOT NULL REFERENCES receipts(id), version INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, fields_json TEXT NOT NULL,
                    actor TEXT NOT NULL, note TEXT NOT NULL,
                    PRIMARY KEY(receipt_id, version)
                );
            """)

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def save(self, result: ExtractionResult) -> str:
        receipt_id = str(uuid.uuid4())
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO receipts(id,result_json) VALUES (?,?)",
                (receipt_id, result.model_dump_json()),
            )
        return receipt_id

    def get(self, receipt_id: str) -> dict:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM receipts WHERE id=?", (receipt_id,)).fetchone()
            if row is None:
                raise KeyError(receipt_id)
            history = connection.execute(
                "SELECT * FROM corrections WHERE receipt_id=? ORDER BY version", (receipt_id,)
            ).fetchall()
        result = json.loads(row["result_json"])
        corrections = [
            {**dict(item), "fields": json.loads(item["fields_json"])} for item in history
        ]
        for item in corrections:
            item.pop("fields_json")
        return {
            "id": receipt_id,
            "created_at": row["created_at"],
            "version": row["version"],
            "result": result,
            "current_fields": corrections[-1]["fields"] if corrections else result["fields"],
            "corrections": corrections,
        }

    def correct(
        self, receipt_id: str, fields: ReceiptFields, expected_version: int, actor: str, note: str
    ) -> int:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT version FROM receipts WHERE id=?", (receipt_id,)
            ).fetchone()
            if row is None:
                raise KeyError(receipt_id)
            if row["version"] != expected_version:
                raise RevisionConflict("Receipt changed; reload before saving corrections")
            version = expected_version + 1
            connection.execute(
                "INSERT INTO corrections(receipt_id,version,fields_json,actor,note) "
                "VALUES (?,?,?,?,?)",
                (receipt_id, version, fields.model_dump_json(), actor, note),
            )
            connection.execute("UPDATE receipts SET version=? WHERE id=?", (version, receipt_id))
        return version
