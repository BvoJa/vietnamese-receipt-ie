"""Download an authorized MC-OCR archive from its organizer-provided HTTPS URL."""

import argparse
import hashlib
import os
import re
import tempfile
from pathlib import Path
from urllib.request import urlopen


def download(url: str, output: Path, expected_sha256: str) -> None:
    if not url.startswith("https://"):
        raise ValueError("Use the HTTPS download URL supplied with your dataset access")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("Expected SHA256 must contain 64 hexadecimal characters")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=output.parent, suffix=".part")
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as stream, urlopen(url, timeout=120) as response:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                digest.update(chunk)
                stream.write(chunk)
        if digest.hexdigest() != expected_sha256.lower():
            raise ValueError("Archive SHA256 mismatch; incomplete or unexpected download")
        os.replace(name, output)
    finally:
        Path(name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    download(args.url, args.output, args.sha256)
    print(f"Verified archive: {args.output}")


if __name__ == "__main__":
    main()
