"""Core data models shared across dataveil modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class DatasetRecord:
    """A single parsed row or line from an input file."""

    source_path: str
    line_number: int
    fields: dict[str, str]
    raw_text: str


@dataclass(slots=True)
class Finding:
    """A detected PII or credential exposure inside a dataset or file."""

    rule_id: str
    category: str
    severity: str
    file_path: str
    line: int
    column: int
    end_column: int
    field_name: str | None
    matched_text: str
    redacted_preview: str
    confidence: float
    reason: str
    ml_score: float | None = None
    ml_explanation: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the finding to a JSON-friendly dictionary."""
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "severity": self.severity,
            "file_path": self.file_path,
            "line": self.line,
            "column": self.column,
            "end_column": self.end_column,
            "field_name": self.field_name,
            "redacted_preview": self.redacted_preview,
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "ml_score": round(self.ml_score, 4) if self.ml_score is not None else None,
            "ml_explanation": list(self.ml_explanation),
        }
