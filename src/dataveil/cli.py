"""Command-line interface for dataveil."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .detectors import scan_record
from .ml_filter import ContextNaiveBayesClassifier
from .models import Finding
from .parsers import discover_files, iter_records, load_tabular_rows
from .privacy import (
    audit_reidentification,
    suggest_quasi_identifiers,
    suggest_sensitive_column,
)
from .redactor import redact_file
from .reporters import (
    format_audit_markdown,
    format_audit_text,
    format_scan_json,
    format_scan_markdown,
    format_scan_sarif,
    format_scan_text,
)
from .synth import generate_demo_dataset


def _write_or_print(content: str, output_path: str | None) -> None:
    if output_path:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content + ("\n" if not content.endswith("\n") else ""), encoding="utf-8")
        print(f"Wrote report to {dest}")
    else:
        print(content)


def _cmd_scan(args: argparse.Namespace) -> int:
    target = Path(args.target)
    files = discover_files(target)
    classifier = None if args.no_ml else ContextNaiveBayesClassifier.default()

    all_findings: list[Finding] = []
    for file_path in files:
        for record in iter_records(file_path):
            record_findings = scan_record(record)
            for finding in record_findings:
                if classifier is not None:
                    classifier.score_finding(finding, record.raw_text)
                if finding.confidence >= args.min_confidence:
                    all_findings.append(finding)

    if args.format == "json":
        rendered = format_scan_json(all_findings, len(files))
    elif args.format == "markdown":
        rendered = format_scan_markdown(all_findings, len(files))
    elif args.format == "sarif":
        rendered = format_scan_sarif(all_findings)
    else:
        rendered = format_scan_text(all_findings, len(files))

    _write_or_print(rendered, args.output)
    if args.fail_on_findings and all_findings:
        return 1
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    target = Path(args.target)
    columns, rows = load_tabular_rows(target)

    if args.quasi_ids:
        quasi_ids = [c.strip() for c in args.quasi_ids.split(",") if c.strip()]
    else:
        quasi_ids = suggest_quasi_identifiers(columns)
        if not quasi_ids:
            print(
                "Error: could not infer quasi-identifier columns automatically; "
                "pass --quasi-ids col1,col2",
                file=sys.stderr,
            )
            return 2

    sensitive = args.sensitive
    if sensitive is None and not args.no_sensitive:
        sensitive = suggest_sensitive_column(columns, exclude=set(quasi_ids))

    report = audit_reidentification(
        rows,
        quasi_ids,
        sensitive_column=sensitive,
        k_threshold=args.min_k,
        l_threshold=args.min_l,
    )

    if args.format == "json":
        rendered = json.dumps(report.to_dict(), indent=2)
    elif args.format == "markdown":
        rendered = format_audit_markdown(report, str(target))
    else:
        rendered = format_audit_text(report, str(target))

    _write_or_print(rendered, args.output)
    if args.fail_on_status == "fail" and report.status == "FAIL":
        return 1
    if args.fail_on_status == "warn" and report.status in {"WARN", "FAIL"}:
        return 1
    return 0


def _cmd_redact(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    output_path = Path(args.output)
    generalize_cols = (
        [c.strip() for c in args.generalize_cols.split(",") if c.strip()]
        if args.generalize_cols
        else []
    )
    summary = redact_file(
        input_path,
        output_path,
        mode=args.mode,
        salt=args.salt,
        generalize_cols=generalize_cols,
    )
    print(
        f"Redacted {summary.input_path} -> {summary.output_path} "
        f"(mode={summary.mode}, replacements={summary.replacements}, "
        f"generalized_cells={summary.generalized_cells})"
    )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    created = generate_demo_dataset(out_dir)
    print(f"Generated {len(created)} synthetic demo file(s) in {out_dir}:")
    for path in created:
        print(f"  - {path}")
    print("\nTry running:")
    print(f"  dataveil scan {out_dir}")
    print(f"  dataveil audit {out_dir / 'patients_raw.csv'} --quasi-ids zip_code,age,gender --sensitive diagnosis")
    print(
        f"  dataveil redact {out_dir / 'patients_raw.csv'} --output {out_dir / 'patients_safe.csv'} "
        "--mode generalize --generalize-cols zip_code,age"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level dataveil CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="dataveil",
        description="Offline ML dataset privacy auditor, PII/secret scanner, and anonymizer.",
    )
    parser.add_argument("--version", action="version", version=f"dataveil {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_p = subparsers.add_parser("scan", help="Scan files or directories for PII and secrets")
    scan_p.add_argument("target", help="File or directory to scan")
    scan_p.add_argument(
        "--format",
        choices=("text", "json", "markdown", "sarif"),
        default="text",
        help="Report output format (default: text)",
    )
    scan_p.add_argument("--output", help="Optional path to write report file")
    scan_p.add_argument(
        "--min-confidence",
        type=float,
        default=0.55,
        help="Minimum blended confidence to report (default: 0.55)",
    )
    scan_p.add_argument(
        "--no-ml",
        action="store_true",
        help="Disable the Naive Bayes context classifier",
    )
    scan_p.add_argument(
        "--fail-on-findings",
        action="store_true",
        help="Return exit code 1 when one or more findings are reported (for CI/pre-commit)",
    )
    scan_p.set_defaults(func=_cmd_scan)

    audit_p = subparsers.add_parser(
        "audit", help="Audit tabular datasets for k-anonymity and l-diversity risk"
    )
    audit_p.add_argument("target", help="CSV, TSV, JSONL, or JSON dataset file")
    audit_p.add_argument("--quasi-ids", help="Comma-separated quasi-identifier columns")
    audit_p.add_argument("--sensitive", help="Sensitive attribute column for l-diversity")
    audit_p.add_argument(
        "--no-sensitive",
        action="store_true",
        help="Skip automatic sensitive column inference",
    )
    audit_p.add_argument("--min-k", type=int, default=5, help="Target k-anonymity threshold (default: 5)")
    audit_p.add_argument("--min-l", type=int, default=2, help="Target l-diversity threshold (default: 2)")
    audit_p.add_argument(
        "--format",
        choices=("text", "json", "markdown"),
        default="text",
        help="Report output format (default: text)",
    )
    audit_p.add_argument("--output", help="Optional path to write report file")
    audit_p.add_argument(
        "--fail-on-status",
        choices=("none", "fail", "warn"),
        default="none",
        help="Return exit code 1 when audit status meets threshold (default: none)",
    )
    audit_p.set_defaults(func=_cmd_audit)

    redact_p = subparsers.add_parser(
        "redact", help="Anonymize PII, credentials, and quasi-identifiers in a file"
    )
    redact_p.add_argument("input", help="Source file to redact")
    redact_p.add_argument("--output", required=True, help="Destination file path")
    redact_p.add_argument(
        "--mode",
        choices=("mask", "pseudonymize", "generalize"),
        default="mask",
        help="Redaction strategy (default: mask)",
    )
    redact_p.add_argument(
        "--salt",
        default="dataveil-local-salt",
        help="Local secret salt for deterministic HMAC pseudonymization",
    )
    redact_p.add_argument(
        "--generalize-cols",
        help="Comma-separated columns to generalize in generalize mode (e.g. age,zip_code)",
    )
    redact_p.set_defaults(func=_cmd_redact)

    demo_p = subparsers.add_parser(
        "demo", help="Generate offline synthetic datasets for trying out dataveil"
    )
    demo_p.add_argument(
        "--output-dir",
        default="dataveil_demo",
        help="Directory where synthetic demo datasets are written",
    )
    demo_p.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the dataveil CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
