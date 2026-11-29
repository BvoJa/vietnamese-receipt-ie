import hashlib
import importlib.util
import io
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "download_mcocr", Path(__file__).parents[1] / "scripts/download_mcocr.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_verified_download_and_failed_checksum(tmp_path, monkeypatch):
    content = b"synthetic archive bytes"
    monkeypatch.setattr(module, "urlopen", lambda *a, **kw: io.BytesIO(content))
    output = tmp_path / "data.zip"
    module.download("https://example.test/data.zip", output, hashlib.sha256(content).hexdigest())
    assert output.read_bytes() == content
    with pytest.raises(FileExistsError):
        module.download("https://example.test/data.zip", output, "0" * 64)
    other = tmp_path / "bad.zip"
    with pytest.raises(ValueError, match="mismatch"):
        module.download("https://example.test/data.zip", other, "0" * 64)
    assert not other.exists() and not list(tmp_path.glob("*.part"))
