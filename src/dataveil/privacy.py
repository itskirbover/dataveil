"""Tabular dataset re-identification risk auditing (k-anonymity & l-diversity).

Measures how easily individuals in a CSV/JSONL ML training dataset can be
re-identified via combinations of quasi-identifiers (such as ZIP code, age,
and gender), and checks sensitive attribute diversity within equivalence classes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

QUASI_ID_HINTS = (
    "zip",
    "postal",
    "age",
    "dob",
    "birth",
    "gender",
    "sex",
    "city",
    "state",
    "country",
    "region",
    "occupation",
    "job",
    "department",
    "education",
    "race",
    "ethnicity",
    "marital",
)

SENSITIVE_HINTS = (
    "diagnosis",
    "disease",
    "condition",
    "salary",
    "income",
    "compensation",
    "credit_score",
    "medical",
    "treatment",
    "outcome",
    "label",
)


@dataclass(slots=True)
class EquivalenceClassSummary:
    """Summary of one quasi-identifier combination (equivalence class)."""

    quasi_values: dict[str, str]
    size: int
    distinct_sensitive_values: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "quasi_values": dict(self.quasi_values),
            "size": self.size,
            "distinct_sensitive_values": self.distinct_sensitive_values,
        }


@dataclass(slots=True)
class PrivacyAuditReport:
    """Quantitative re-identification risk metrics for a tabular dataset."""

    total_rows: int
    quasi_identifiers: list[str]
    sensitive_column: str | None
    equivalence_class_count: int
    k_anonymity: int
    l_diversity: int | None
    unique_row_count: int
    uniqueness_rate: float
    worst_case_prosecutor_risk: float
    average_prosecutor_risk: float
    k_threshold: int
    l_threshold: int
    status: str
    risky_classes: list[EquivalenceClassSummary] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "quasi_identifiers": list(self.quasi_identifiers),
            "sensitive_column": self.sensitive_column,
            "equivalence_class_count": self.equivalence_class_count,
            "k_anonymity": self.k_anonymity,
            "l_diversity": self.l_diversity,
            "unique_row_count": self.unique_row_count,
            "uniqueness_rate": round(self.uniqueness_rate, 4),
            "worst_case_prosecutor_risk": round(self.worst_case_prosecutor_risk, 4),
            "average_prosecutor_risk": round(self.average_prosecutor_risk, 4),
            "k_threshold": self.k_threshold,
            "l_threshold": self.l_threshold,
            "status": self.status,
            "risky_classes": [item.to_dict() for item in self.risky_classes],
            "recommendations": list(self.recommendations),
        }


def suggest_quasi_identifiers(columns: list[str]) -> list[str]:
    """Infer likely quasi-identifier columns from column names."""
    suggested: list[str] = []
    for col in columns:
        lowered = col.lower()
        if any(hint in lowered for hint in QUASI_ID_HINTS):
            suggested.append(col)
    return suggested


def suggest_sensitive_column(columns: list[str], exclude: set[str] | None = None) -> str | None:
    """Infer a likely sensitive target column for l-diversity checks."""
    excluded = exclude or set()
    for col in columns:
        if col in excluded:
            continue
        lowered = col.lower()
        if any(hint in lowered for hint in SENSITIVE_HINTS):
            return col
    return None


def audit_reidentification(
    rows: list[dict[str, str]],
    quasi_identifiers: list[str],
    *,
    sensitive_column: str | None = None,
    k_threshold: int = 5,
    l_threshold: int = 2,
    max_risky_examples: int = 5,
) -> PrivacyAuditReport:
    """Compute k-anonymity, distinct l-diversity, and prosecutor risk metrics."""
    if not quasi_identifiers:
        raise ValueError("At least one quasi-identifier column is required for privacy auditing.")

    total_rows = len(rows)
    if total_rows == 0:
        return PrivacyAuditReport(
            total_rows=0,
            quasi_identifiers=list(quasi_identifiers),
            sensitive_column=sensitive_column,
            equivalence_class_count=0,
            k_anonymity=0,
            l_diversity=0 if sensitive_column is not None else None,
            unique_row_count=0,
            uniqueness_rate=0.0,
            worst_case_prosecutor_risk=0.0,
            average_prosecutor_risk=0.0,
            k_threshold=k_threshold,
            l_threshold=l_threshold,
            status="WARN",
            risky_classes=[],
            recommendations=["Dataset contains 0 rows; add data before running re-identification audit."],
        )

    available_cols = set().union(*(row.keys() for row in rows))
    missing_qids = [col for col in quasi_identifiers if col not in available_cols]
    if missing_qids:
        raise ValueError(
            f"Quasi-identifier column(s) not found in dataset: {', '.join(missing_qids)}"
        )
    if sensitive_column is not None and sensitive_column not in available_cols:
        raise ValueError(f"Sensitive column not found in dataset: {sensitive_column}")

    class_counts: Counter[tuple[str, ...]] = Counter()
    sensitive_by_class: dict[tuple[str, ...], set[str]] = defaultdict(set)

    for row in rows:
        key = tuple(str(row.get(col, "")).strip() or "<MISSING>" for col in quasi_identifiers)
        class_counts[key] += 1
        if sensitive_column is not None:
            sensitive_by_class[key].add(str(row.get(sensitive_column, "")).strip() or "<MISSING>")

    min_k = min(class_counts.values())
    unique_rows = sum(count for count in class_counts.values() if count == 1)
    uniqueness_rate = unique_rows / total_rows
    worst_case_risk = 1.0 / min_k
    average_risk = len(class_counts) / total_rows

    min_l: int | None = None
    if sensitive_column is not None:
        min_l = min(len(vals) for vals in sensitive_by_class.values())

    risky_keys = sorted(class_counts.items(), key=lambda kv: (kv[1], kv[0]))
    risky_classes: list[EquivalenceClassSummary] = []
    for key_tuple, size in risky_keys[:max_risky_examples]:
        if size >= k_threshold and (
            sensitive_column is None or len(sensitive_by_class[key_tuple]) >= l_threshold
        ):
            continue
        risky_classes.append(
            EquivalenceClassSummary(
                quasi_values=dict(zip(quasi_identifiers, key_tuple)),
                size=size,
                distinct_sensitive_values=(
                    len(sensitive_by_class[key_tuple]) if sensitive_column is not None else None
                ),
            )
        )

    recommendations: list[str] = []
    if min_k < k_threshold:
        recommendations.append(
            f"Dataset achieves only k={min_k} anonymity (target k>={k_threshold}); "
            "generalize quasi-identifiers (e.g., 3-digit ZIP prefixes, 10-year age buckets)."
        )
    if unique_rows > 0:
        recommendations.append(
            f"{unique_rows}/{total_rows} rows ({uniqueness_rate:.1%}) are uniquely identifiable "
            "and vulnerable to linkage attacks."
        )
    if min_l is not None and min_l < l_threshold:
        recommendations.append(
            f"Sensitive column '{sensitive_column}' achieves only l={min_l} diversity "
            f"(target l>={l_threshold}); merge or suppress homogeneous equivalence classes."
        )

    if min_k < k_threshold or (min_l is not None and min_l < l_threshold):
        status = "FAIL" if min_k <= 2 or (min_l is not None and min_l == 1) else "WARN"
    else:
        status = "PASS"
        recommendations.append(
            f"Dataset meets configured thresholds (k={min_k} >= {k_threshold}"
            + (f", l={min_l} >= {l_threshold}" if min_l is not None else "")
            + ")."
        )

    return PrivacyAuditReport(
        total_rows=total_rows,
        quasi_identifiers=list(quasi_identifiers),
        sensitive_column=sensitive_column,
        equivalence_class_count=len(class_counts),
        k_anonymity=min_k,
        l_diversity=min_l,
        unique_row_count=unique_rows,
        uniqueness_rate=uniqueness_rate,
        worst_case_prosecutor_risk=worst_case_risk,
        average_prosecutor_risk=average_risk,
        k_threshold=k_threshold,
        l_threshold=l_threshold,
        status=status,
        risky_classes=risky_classes,
        recommendations=recommendations,
    )
