"""Portable, write-once JSON records with an inline SHA-256 integrity check."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
import os
from tempfile import NamedTemporaryFile

FORMAT = "rua.session.1"


def _encode(obj: dict) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def save(path: str | Path, result: dict) -> str:
    """Publish a complete receipt once. Even racing writers cannot replace it."""
    path = Path(path)
    payload = {"format": FORMAT, "result": result}
    digest = hashlib.sha256(_encode(payload)).hexdigest()
    data = _encode(dict(payload, sha256=digest)) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(f.name, 0o444)
        os.link(f.name, path)
    finally:
        os.unlink(f.name)
    return digest


def read(path: str | Path) -> dict:
    record = json.loads(Path(path).read_bytes())
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise ValueError("unknown receipt format")
    digest = record.pop("sha256", None)
    if not isinstance(digest, str) or not hmac.compare_digest(
        digest, hashlib.sha256(_encode(record)).hexdigest()
    ):
        raise ValueError("receipt integrity check failed")
    if not isinstance(record.get("result"), dict):
        raise ValueError("expected a session result")
    return record["result"]
