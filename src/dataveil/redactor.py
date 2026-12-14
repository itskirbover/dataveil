"""Offline deterministic redaction, HMAC pseudonymization, and QI generalization."""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .detectors import DEFAULT_RULES, DetectionRule, scan_text


@dataclass(slots=True)
class RedactionSummary:
    """Statistics produced after redacting or anonymizing a file."""

    input_path: str
    output_path: str
    mode: str
    replacements: int
    generalized_cells: int


def pseudonymize_value(value: str, category: str, salt: str) -> str:
    """Create a deterministic HMAC-SHA256 pseudonym preserving joinability without raw PII."""
    digest = hmac.new(
        salt.encode("utf-8"),
        f"{category}:{value}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:12]
    return f"{category}_{digest}"


def generalize_value(column_name: str, raw_value: str) -> str:
    """Generalize common quasi-identifiers (ages -> 10-year bands, ZIPs -> 3-digit prefix)."""
    value = raw_value.strip()
    if not value:
        return value
    lowered = column_name.lower()

    if "age" in lowered:
        try:
            age = int(float(value))
            low = (age // 10) * 10
            return f"{low}-{low + 9}"
        except ValueError:
            return value

    if "zip" in lowered or "postal" in lowered:
        digits = "".join(ch for ch in value if ch.isdigit())
        if len(digits) >= 3:
            return f"{digits[:3]}**"
        return "***"

    if "dob" in lowered or "birth" in lowered:
        if len(value) >= 4 and value[:4].isdigit():
            return value[:4]

    return value


def redact_string(
    text: str,
    *,
    mode: str = "mask",
    salt: str = "dataveil-local-salt",
    rules: tuple[DetectionRule, ...] = DEFAULT_RULES,
) -> tuple[str, int]:
    """Replace all detected PII/secret spans in a string using mask or pseudonymize mode."""
    findings = scan_text(text, rules=rules)
    if not findings:
        return text, 0

    # Replace from right to left so earlier string offsets remain valid.
    ordered = sorted(findings, key=lambda f: (f.column, f.end_column), reverse=True)
    result = text
    applied = 0
    last_start = len(result) + 1

    for finding in ordered:
        start = finding.column - 1
        end = finding.end_column - 1
        if end > last_start:
            continue
        if mode == "pseudonymize":
            replacement = pseudonymize_value(finding.matched_text, finding.category, salt)
        else:
            replacement = f"[REDACTED:{finding.category}]"
        result = result[:start] + replacement + result[end:]
        last_start = start
        applied += 1

    return result, applied


def _redact_json_object(
    obj: Any,
    *,
    mode: str,
    salt: str,
    generalize_cols: set[str],
    current_key: str = "",
) -> tuple[Any, int, int]:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        total_rep = 0
        total_gen = 0
        for key, value in obj.items():
            new_val, rep, gen = _redact_json_object(
                value,
                mode=mode,
                salt=salt,
                generalize_cols=generalize_cols,
                current_key=str(key),
            )
            out[key] = new_val
            total_rep += rep
            total_gen += gen
        return out, total_rep, total_gen

    if isinstance(obj, list):
        out_list: list[Any] = []
        total_rep = 0
        total_gen = 0
        for item in obj:
            new_item, rep, gen = _redact_json_object(
                item,
                mode=mode,
                salt=salt,
                generalize_cols=generalize_cols,
                current_key=current_key,
            )
            out_list.append(new_item)
            total_rep += rep
            total_gen += gen
        return out_list, total_rep, total_gen

    if isinstance(obj, str):
        if mode == "generalize" and current_key in generalize_cols:
            generalized = generalize_value(current_key, obj)
            return generalized, 0, int(generalized != obj)
        redacted, rep = redact_string(
            obj,
            mode="pseudonymize" if mode == "pseudonymize" else "mask",
            salt=salt,
        )
        return redacted, rep, 0

    if isinstance(obj, (int, float)) and mode == "generalize" and current_key in generalize_cols:
        generalized = generalize_value(current_key, str(obj))
        return generalized, 0, 1

    return obj, 0, 0


def _atomic_write_text(output_path: Path, content: str) -> None:
    """Write text to a sibling temporary file then atomically replace output_path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(output_path.parent), prefix=".dataveil_tmp_")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def redact_file(
    input_path: Path,
    output_path: Path,
    *,
    mode: str = "mask",
    salt: str = "dataveil-local-salt",
    generalize_cols: list[str] | None = None,
) -> RedactionSummary:
    """Anonymize a CSV, TSV, JSONL, JSON, or plain-text file to output_path."""
    if mode not in {"mask", "pseudonymize", "generalize"}:
        raise ValueError(f"Unsupported redaction mode: {mode}")

    gen_set = set(generalize_cols or [])
    suffix = input_path.suffix.lower()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    replacements = 0
    generalized_cells = 0

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with input_path.open("r", encoding="utf-8", errors="replace", newline="") as src:
            reader = csv.DictReader(src, delimiter=delimiter)
            fieldnames = list(reader.fieldnames or [])
            rows_out: list[dict[str, str]] = []
            for row in reader:
                new_row: dict[str, str] = {}
                for col in fieldnames:
                    val = row.get(col) or ""
                    if mode == "generalize" and col in gen_set:
                        new_val = generalize_value(col, val)
                        if new_val != val:
                            generalized_cells += 1
                        val = new_val
                    redacted, rep = redact_string(
                        val,
                        mode="pseudonymize" if mode == "pseudonymize" else "mask",
                        salt=salt,
                    )
                    replacements += rep
                    new_row[col] = redacted
                rows_out.append(new_row)

        fd, tmp_name = tempfile.mkstemp(dir=str(output_path.parent), prefix=".dataveil_tmp_")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as dst:
                writer = csv.DictWriter(dst, fieldnames=fieldnames, delimiter=delimiter)
                writer.writeheader()
                writer.writerows(rows_out)
            os.replace(tmp_path, output_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    elif suffix in {".jsonl", ".ndjson"}:
        lines_out: list[str] = []
        with input_path.open("r", encoding="utf-8", errors="replace") as src:
            for raw_line in src:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                    new_obj, rep, gen = _redact_json_object(
                        parsed,
                        mode=mode,
                        salt=salt,
                        generalize_cols=gen_set,
                    )
                    replacements += rep
                    generalized_cells += gen
                    lines_out.append(json.dumps(new_obj, ensure_ascii=False))
                except json.JSONDecodeError:
                    redacted, rep = redact_string(
                        stripped,
                        mode="pseudonymize" if mode == "pseudonymize" else "mask",
                        salt=salt,
                    )
                    replacements += rep
                    lines_out.append(redacted)
        _atomic_write_text(
            output_path,
            "\n".join(lines_out) + ("\n" if lines_out else ""),
        )

    elif suffix == ".json":
        raw_text = input_path.read_text(encoding="utf-8", errors="replace")
        try:
            parsed = json.loads(raw_text)
            new_obj, rep, gen = _redact_json_object(
                parsed,
                mode=mode,
                salt=salt,
                generalize_cols=gen_set,
            )
            replacements += rep
            generalized_cells += gen
            rendered = json.dumps(new_obj, indent=2, ensure_ascii=False) + "\n"
        except json.JSONDecodeError:
            rendered, rep = redact_string(
                raw_text,
                mode="pseudonymize" if mode == "pseudonymize" else "mask",
                salt=salt,
            )
            replacements += rep
        _atomic_write_text(output_path, rendered)

    else:
        raw_text = input_path.read_text(encoding="utf-8", errors="replace")
        redacted, rep = redact_string(
            raw_text,
            mode="pseudonymize" if mode == "pseudonymize" else "mask",
            salt=salt,
        )
        replacements += rep
        _atomic_write_text(output_path, redacted)

    return RedactionSummary(
        input_path=str(input_path),
        output_path=str(output_path),
        mode=mode,
        replacements=replacements,
        generalized_cells=generalized_cells,
    )
