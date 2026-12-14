"""Streaming readers for CSV, TSV, JSONL, JSON, and plain-text datasets."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .models import DatasetRecord

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".pytest_cache",
    "dist",
    "build",
}

BINARY_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".gz",
    ".tar",
    ".bz2",
    ".xz",
    ".7z",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".pyc",
    ".pyo",
    ".woff",
    ".woff2",
    ".ttf",
    ".mp3",
    ".mp4",
    ".wav",
    ".bin",
    ".pt",
    ".pth",
    ".onnx",
    ".safetensors",
    ".parquet",
}


def is_binary_file(path: Path, sample_bytes: int = 2048) -> bool:
    """Detect binary files without relying solely on file extension via null-byte sniffing."""
    try:
        with path.open("rb") as handle:
            chunk = handle.read(sample_bytes)
    except OSError:
        return True
    return b"\x00" in chunk


def discover_files(target: Path) -> list[Path]:
    """Return sorted list of scannable text/dataset files under target."""
    if not target.exists():
        raise FileNotFoundError(f"Path not found: {target}")
    if target.is_file():
        if target.suffix.lower() in BINARY_EXTENSIONS or is_binary_file(target):
            return []
        return [target]

    found: list[Path] = []
    for path in sorted(target.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() in BINARY_EXTENSIONS:
            continue
        if is_binary_file(path):
            continue
        found.append(path)
    return found


def flatten_json(obj: Any, prefix: str = "") -> dict[str, str]:
    """Flatten nested JSON dicts/lists into dot-separated key -> string pairs."""
    flat: dict[str, str] = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, (dict, list)):
                flat.update(flatten_json(value, full_key))
            elif value is not None:
                flat[full_key] = str(value)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            full_key = f"{prefix}[{idx}]"
            if isinstance(item, (dict, list)):
                flat.update(flatten_json(item, full_key))
            elif item is not None:
                flat[full_key] = str(item)
    elif obj is not None:
        flat[prefix or "value"] = str(obj)
    return flat


def iter_records(path: Path) -> Iterator[DatasetRecord]:
    """Stream DatasetRecord items from CSV, TSV, JSONL, JSON, or text files."""
    suffix = path.suffix.lower()
    source = str(path)

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            for row_idx, row in enumerate(reader, start=2):
                cleaned: dict[str, str] = {}
                for col_name, value in row.items():
                    if col_name is None:
                        continue
                    cleaned[col_name] = "" if value is None else str(value)
                raw = delimiter.join(cleaned.values())
                yield DatasetRecord(
                    source_path=source,
                    line_number=row_idx,
                    fields=cleaned,
                    raw_text=raw,
                )
        return

    if suffix in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                    fields = flatten_json(parsed)
                except json.JSONDecodeError:
                    fields = {"line": stripped}
                yield DatasetRecord(
                    source_path=source,
                    line_number=line_no,
                    fields=fields,
                    raw_text=stripped,
                )
        return

    if suffix == ".json":
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            content = handle.read()
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            for line_no, line in enumerate(content.splitlines(), start=1):
                yield DatasetRecord(
                    source_path=source,
                    line_number=line_no,
                    fields={"line": line},
                    raw_text=line,
                )
            return

        if isinstance(parsed, list):
            for idx, item in enumerate(parsed, start=1):
                fields = flatten_json(item)
                yield DatasetRecord(
                    source_path=source,
                    line_number=idx,
                    fields=fields,
                    raw_text=json.dumps(item, ensure_ascii=False),
                )
        else:
            fields = flatten_json(parsed)
            yield DatasetRecord(
                source_path=source,
                line_number=1,
                fields=fields,
                raw_text=content.strip(),
            )
        return

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            text = raw_line.rstrip("\r\n")
            yield DatasetRecord(
                source_path=source,
                line_number=line_no,
                fields={"line": text},
                raw_text=text,
            )


def load_tabular_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Load CSV, TSV, JSONL, or JSON-array files into (columns, rows)."""
    rows: list[dict[str, str]] = []
    columns: list[str] = []
    seen_cols: set[str] = set()

    for record in iter_records(path):
        rows.append(record.fields)
        for col in record.fields:
            if col not in seen_cols:
                seen_cols.add(col)
                columns.append(col)
    return columns, rows
