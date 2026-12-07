"""Shared project paths, hashes, and result file serialization."""

import csv
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]


def absolute_path(value: str | Path) -> Path:
    """Resolve relative paths from the project root."""
    return (ROOT / Path(value).expanduser()).resolve()


def require(condition: bool, message: str) -> None:
    """Raise a readable error when a required condition fails."""
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def object_hash(payload: Any) -> str:
    canonical = json.dumps(portable_json(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def portable_json(value: Any) -> Any:
    """Represent non-finite floats with the established JSON values."""
    if isinstance(value, dict):
        return {key: portable_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable_json(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        if value > 0:
            return "Infinity"
        if value < 0:
            return "-Infinity"
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    """Write the result JSON format and atomically replace the destination."""
    staged = path.with_suffix(path.suffix + ".tmp")
    encoded = json.dumps(portable_json(payload), ensure_ascii=False, indent=2, allow_nan=False)
    staged.write_text(encoded + "\n", encoding="utf-8")
    staged.replace(path)


def read(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def table(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write result CSV columns in the order of the first row."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                for k, v in row.items()
            }
            for row in rows
        )
