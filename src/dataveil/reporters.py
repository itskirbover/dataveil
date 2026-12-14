"""Reporters outputting scan and privacy audit results as text, JSON, Markdown, or SARIF 2.1.0."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from . import __version__
from .models import Finding
from .privacy import PrivacyAuditReport

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}

SARIF_LEVEL = {
    "critical": "error",
    "high": "error",
    "medium": "warning",
    "low": "note",
}


def format_scan_text(findings: list[Finding], scanned_files: int) -> str:
    """Format PII/secret scan results for terminal output."""
    counts = Counter(f.severity for f in findings)
    lines = [
        f"dataveil scan summary — {scanned_files} file(s) scanned, {len(findings)} finding(s)",
        f"  critical: {counts['critical']} | high: {counts['high']} | "
        f"medium: {counts['medium']} | low: {counts['low']}",
    ]
    if not findings:
        lines.append("  No PII or credential exposures detected above threshold.")
        return "\n".join(lines)

    lines.append("")
    ordered = sorted(
        findings,
        key=lambda f: (SEVERITY_ORDER.get(f.severity, 9), f.file_path, f.line, f.column),
    )
    for item in ordered:
        loc = f"{item.file_path}:{item.line}:{item.column}"
        col_part = f" [field={item.field_name}]" if item.field_name else ""
        ml_part = ""
        if item.ml_score is not None:
            why = ", ".join(item.ml_explanation[:3])
            ml_part = f" | ml_p={item.ml_score:.2f} ({why})"
        lines.append(
            f"[{item.severity.upper():8s}] {item.rule_id} {item.category} at {loc}{col_part} "
            f"-> {item.redacted_preview} (conf={item.confidence:.2f}{ml_part})"
        )
    return "\n".join(lines)


def format_scan_json(findings: list[Finding], scanned_files: int) -> str:
    """Format scan findings as structured JSON."""
    payload: dict[str, Any] = {
        "tool": "dataveil",
        "version": __version__,
        "scanned_files": scanned_files,
        "finding_count": len(findings),
        "severity_counts": dict(Counter(f.severity for f in findings)),
        "findings": [f.to_dict() for f in findings],
    }
    return json.dumps(payload, indent=2)


def format_scan_markdown(findings: list[Finding], scanned_files: int) -> str:
    """Format scan findings as a Markdown report."""
    counts = Counter(f.severity for f in findings)
    lines = [
        "# dataveil Privacy & Secret Scan Report",
        "",
        f"- **Files scanned**: {scanned_files}",
        f"- **Findings**: {len(findings)} "
        f"(critical: {counts['critical']}, high: {counts['high']}, "
        f"medium: {counts['medium']}, low: {counts['low']})",
        "",
    ]
    if not findings:
        lines.append("_No findings detected above the configured confidence threshold._")
        return "\n".join(lines)

    lines.extend(
        [
            "| Severity | Rule | Category | Location | Preview | Confidence | ML Explanation |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in findings:
        loc = f"`{item.file_path}:{item.line}`"
        if item.field_name:
            loc += f" (`{item.field_name}`)"
        ml_info = ", ".join(item.ml_explanation[:2]) if item.ml_explanation else "n/a"
        lines.append(
            f"| {item.severity.upper()} | `{item.rule_id}` | {item.category} | {loc} | "
            f"`{item.redacted_preview}` | {item.confidence:.2f} | {ml_info} |"
        )
    return "\n".join(lines)


def format_scan_sarif(findings: list[Finding]) -> str:
    """Format scan findings as SARIF 2.1.0 for GitHub Code Scanning & IDE viewers."""
    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for item in findings:
        if item.rule_id not in rules_by_id:
            rules_by_id[item.rule_id] = {
                "id": item.rule_id,
                "name": item.category,
                "shortDescription": {"text": f"Detected {item.category} exposure"},
                "defaultConfiguration": {
                    "level": SARIF_LEVEL.get(item.severity, "warning")
                },
            }

        msg = f"{item.category} detected ({item.redacted_preview}): {item.reason}"
        if item.ml_score is not None:
            msg += f" [ML score={item.ml_score:.2f}]"

        results.append(
            {
                "ruleId": item.rule_id,
                "level": SARIF_LEVEL.get(item.severity, "warning"),
                "message": {"text": msg},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": item.file_path},
                            "region": {
                                "startLine": max(1, item.line),
                                "startColumn": max(1, item.column),
                                "endColumn": max(item.column + 1, item.end_column),
                            },
                        }
                    }
                ],
                "properties": {
                    "category": item.category,
                    "confidence": round(item.confidence, 4),
                    "field_name": item.field_name,
                    "ml_score": round(item.ml_score, 4) if item.ml_score is not None else None,
                    "ml_explanation": list(item.ml_explanation),
                },
            }
        )

    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "dataveil",
                        "version": __version__,
                        "informationUri": "https://github.com/itskirbover/dataveil",
                        "rules": list(rules_by_id.values()),
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, indent=2)


def format_audit_text(report: PrivacyAuditReport, dataset_path: str) -> str:
    """Format tabular k-anonymity / l-diversity report for terminal output."""
    lines = [
        f"dataveil privacy audit — {dataset_path}",
        f"  Status                 : {report.status}",
        f"  Total rows             : {report.total_rows}",
        f"  Quasi-identifiers      : {', '.join(report.quasi_identifiers) or '(none)'}",
        f"  Equivalence classes    : {report.equivalence_class_count}",
        f"  k-Anonymity (min k)    : {report.k_anonymity} (target >= {report.k_threshold})",
        f"  Unique rows (k=1)      : {report.unique_row_count} ({report.uniqueness_rate:.1%})",
        f"  Worst prosecutor risk  : {report.worst_case_prosecutor_risk:.1%}",
        f"  Avg prosecutor risk    : {report.average_prosecutor_risk:.1%}",
    ]
    if report.sensitive_column is not None:
        lines.append(
            f"  l-Diversity ({report.sensitive_column}) : {report.l_diversity} "
            f"(target >= {report.l_threshold})"
        )

    if report.risky_classes:
        lines.append("")
        lines.append("  Riskiest equivalence classes:")
        for item in report.risky_classes:
            qvals = ", ".join(f"{k}={v}" for k, v in item.quasi_values.items())
            l_part = (
                f", distinct_sensitive={item.distinct_sensitive_values}"
                if item.distinct_sensitive_values is not None
                else ""
            )
            lines.append(f"    - ({qvals}) -> size={item.size}{l_part}")

    if report.recommendations:
        lines.append("")
        lines.append("  Recommendations:")
        for rec in report.recommendations:
            lines.append(f"    * {rec}")
    return "\n".join(lines)


def format_audit_markdown(report: PrivacyAuditReport, dataset_path: str) -> str:
    """Format tabular privacy audit report as Markdown."""
    lines = [
        "# dataveil Re-Identification Risk Audit",
        "",
        f"- **Dataset**: `{dataset_path}`",
        f"- **Status**: **{report.status}**",
        f"- **Rows**: {report.total_rows}",
        f"- **Quasi-identifiers**: {', '.join(f'`{c}`' for c in report.quasi_identifiers)}",
        f"- **k-Anonymity**: `{report.k_anonymity}` (target `>= {report.k_threshold}`)",
        f"- **Uniqueness rate (k=1)**: `{report.uniqueness_rate:.1%}` ({report.unique_row_count} rows)",
        f"- **Worst-case prosecutor risk**: `{report.worst_case_prosecutor_risk:.1%}`",
        f"- **Average prosecutor risk**: `{report.average_prosecutor_risk:.1%}`",
    ]
    if report.sensitive_column is not None:
        lines.append(
            f"- **l-Diversity (`{report.sensitive_column}`)**: `{report.l_diversity}` "
            f"(target `>= {report.l_threshold}`)"
        )
    if report.recommendations:
        lines.extend(["", "## Recommendations"])
        for rec in report.recommendations:
            lines.append(f"- {rec}")
    return "\n".join(lines)
