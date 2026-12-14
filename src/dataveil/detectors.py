"""Multi-signal PII and credential detectors using regex, checksums, and entropy."""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .models import DatasetRecord, Finding
from .parsers import iter_records

EMAIL_RE = re.compile(
    r"\b[a-zA-Z0-9._%+-]{1,64}@[a-zA-Z0-9.-]{1,253}\.[a-zA-Z]{2,24}\b"
)
US_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)
CREDIT_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b")
GITHUB_TOKEN_RE = re.compile(
    r"\b(?:ghp_[A-Za-z0-9]{36}|gho_[A-Za-z0-9]{36}|ghu_[A-Za-z0-9]{36}|"
    r"ghs_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,82})\b"
)
JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
)
PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
)
GENERIC_SECRET_RE = re.compile(
    r"(?i)\b[A-Za-z0-9_-]*(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|"
    r"client[_-]?secret|password|passwd|private[_-]?token)\b\s*[:=]\s*['\"]?"
    r"([A-Za-z0-9_\-/+=]{16,128})['\"]?"
)

PLACEHOLDER_WORDS = {
    "example",
    "placeholder",
    "changeme",
    "your_api_key",
    "your-api-key",
    "replace_me",
    "dummy",
    "sample",
    "test_key",
    "not_a_real_key",
}


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits per character) for secret verification."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def luhn_check(raw_number: str) -> bool:
    """Validate candidate payment card numbers using the Luhn checksum algorithm."""
    digits = [int(ch) for ch in raw_number if ch.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    # Reject trivial repeated digits such as 0000000000000000
    if len(set(digits)) == 1:
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def preview_redact(value: str) -> str:
    """Mask sensitive text while keeping tiny prefix/suffix for triage."""
    cleaned = value.strip()
    if len(cleaned) <= 6:
        return "***"
    if "@" in cleaned:
        local, _, domain = cleaned.partition("@")
        prefix = local[:2] if len(local) >= 2 else local[:1]
        return f"{prefix}***@{domain}"
    return f"{cleaned[:3]}***{cleaned[-2:]}"


def _valid_ipv4(text: str) -> tuple[bool, str, float]:
    try:
        addr = ipaddress.IPv4Address(text)
    except ipaddress.AddressValueError:
        return False, "", 0.0
    if addr.is_loopback or addr.is_unspecified:
        return False, "", 0.0
    if addr.is_private:
        return True, "Private RFC1918 IPv4 address", 0.55
    return True, "Public routable IPv4 address", 0.78


def _valid_credit_card(text: str) -> tuple[bool, str, float]:
    stripped = text.strip()
    if not luhn_check(stripped):
        return False, "", 0.0
    digits = "".join(ch for ch in stripped if ch.isdigit())
    # Standard card prefixes: Visa (4), Mastercard (51-55/2221-2720), Amex (34/37), Discover (6)
    known_prefix = digits.startswith(("34", "37", "4", "5", "6")) or (
        2221 <= int(digits[:4]) <= 2720
    )
    if known_prefix:
        return True, "Passes Luhn checksum with recognized issuer prefix", 0.94
    return True, "Passes Luhn checksum (unrecognized issuer prefix)", 0.72


def _valid_generic_secret(text: str) -> tuple[bool, str, float]:
    lowered = text.lower()
    if any(word in lowered for word in PLACEHOLDER_WORDS):
        return False, "", 0.0
    entropy = shannon_entropy(text)
    if entropy < 3.3:
        return False, "", 0.0
    confidence = min(0.95, 0.60 + (entropy - 3.3) * 0.22)
    return True, f"High-entropy credential assignment (H={entropy:.2f} bits/char)", confidence


@dataclass(frozen=True, slots=True)
class DetectionRule:
    """Declarative specification for a PII or secret detector rule."""

    rule_id: str
    category: str
    severity: str
    pattern: re.Pattern[str]
    base_confidence: float
    default_reason: str
    capture_group: int = 0
    validator: Callable[[str], tuple[bool, str, float]] | None = None


DEFAULT_RULES: tuple[DetectionRule, ...] = (
    DetectionRule(
        rule_id="DV-PII-001",
        category="EMAIL",
        severity="medium",
        pattern=EMAIL_RE,
        base_confidence=0.88,
        default_reason="Matched email address pattern",
    ),
    DetectionRule(
        rule_id="DV-PII-002",
        category="US_SSN",
        severity="critical",
        pattern=US_SSN_RE,
        base_confidence=0.92,
        default_reason="Matched valid U.S. SSN area/group/serial format",
    ),
    DetectionRule(
        rule_id="DV-PII-003",
        category="PHONE",
        severity="medium",
        pattern=PHONE_RE,
        base_confidence=0.76,
        default_reason="Matched North American / international phone number",
    ),
    DetectionRule(
        rule_id="DV-PII-004",
        category="CREDIT_CARD",
        severity="critical",
        pattern=CREDIT_CARD_RE,
        base_confidence=0.90,
        default_reason="Matched Luhn-valid payment card number",
        validator=_valid_credit_card,
    ),
    DetectionRule(
        rule_id="DV-PII-005",
        category="IPV4",
        severity="low",
        pattern=IPV4_RE,
        base_confidence=0.70,
        default_reason="Matched IPv4 address",
        validator=_valid_ipv4,
    ),
    DetectionRule(
        rule_id="DV-SEC-001",
        category="AWS_ACCESS_KEY",
        severity="critical",
        pattern=AWS_KEY_RE,
        base_confidence=0.97,
        default_reason="Matched AWS IAM access key ID prefix and length",
    ),
    DetectionRule(
        rule_id="DV-SEC-002",
        category="GITHUB_TOKEN",
        severity="critical",
        pattern=GITHUB_TOKEN_RE,
        base_confidence=0.98,
        default_reason="Matched GitHub personal/OAuth/fine-grained access token",
    ),
    DetectionRule(
        rule_id="DV-SEC-003",
        category="JWT_TOKEN",
        severity="high",
        pattern=JWT_RE,
        base_confidence=0.91,
        default_reason="Matched 3-segment Base64URL JSON Web Token",
    ),
    DetectionRule(
        rule_id="DV-SEC-004",
        category="PRIVATE_KEY",
        severity="critical",
        pattern=PRIVATE_KEY_RE,
        base_confidence=0.99,
        default_reason="Matched PEM private key header",
    ),
    DetectionRule(
        rule_id="DV-SEC-005",
        category="GENERIC_SECRET",
        severity="high",
        pattern=GENERIC_SECRET_RE,
        base_confidence=0.80,
        default_reason="Matched high-entropy secret assignment",
        capture_group=1,
        validator=_valid_generic_secret,
    ),
)


SEVERITY_RANK = {"critical": 4, "high": 3, "medium": 2, "low": 1}


def _deduplicate_overlapping_spans(findings: list[Finding]) -> list[Finding]:
    """Keep the strongest finding when multiple rules match overlapping character spans."""
    if len(findings) <= 1:
        return findings

    ranked = sorted(
        findings,
        key=lambda f: (
            SEVERITY_RANK.get(f.severity, 0),
            f.confidence,
            f.end_column - f.column,
        ),
        reverse=True,
    )
    kept: list[Finding] = []
    for candidate in ranked:
        overlaps = any(
            not (candidate.end_column <= existing.column or candidate.column >= existing.end_column)
            for existing in kept
        )
        if not overlaps:
            kept.append(candidate)

    kept.sort(key=lambda f: (f.column, f.end_column))
    return kept


def scan_text(
    text: str,
    *,
    file_path: str = "<memory>",
    line: int = 1,
    field_name: str | None = None,
    rules: tuple[DetectionRule, ...] = DEFAULT_RULES,
) -> list[Finding]:
    """Scan a single string value and return all non-overlapping matching findings."""
    findings: list[Finding] = []
    if not text:
        return findings

    for rule in rules:
        for match in rule.pattern.finditer(text):
            token = match.group(rule.capture_group).strip()
            if not token:
                continue
            start_col = match.start(rule.capture_group) + 1
            end_col = match.end(rule.capture_group) + 1
            reason = rule.default_reason
            confidence = rule.base_confidence

            if rule.validator is not None:
                is_valid, custom_reason, custom_conf = rule.validator(token)
                if not is_valid:
                    continue
                reason = custom_reason
                confidence = custom_conf

            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    category=rule.category,
                    severity=rule.severity,
                    file_path=file_path,
                    line=line,
                    column=start_col,
                    end_column=end_col,
                    field_name=field_name,
                    matched_text=token,
                    redacted_preview=preview_redact(token),
                    confidence=confidence,
                    reason=reason,
                )
            )
    return _deduplicate_overlapping_spans(findings)


def scan_record(
    record: DatasetRecord,
    *,
    rules: tuple[DetectionRule, ...] = DEFAULT_RULES,
) -> list[Finding]:
    """Scan every field in a parsed DatasetRecord."""
    findings: list[Finding] = []
    for field_name, value in record.fields.items():
        if not value:
            continue
        findings.extend(
            scan_text(
                value,
                file_path=record.source_path,
                line=record.line_number,
                field_name=None if field_name == "line" else field_name,
                rules=rules,
            )
        )
    return findings


def scan_file(
    path: Path,
    *,
    rules: tuple[DetectionRule, ...] = DEFAULT_RULES,
) -> list[Finding]:
    """Stream and scan an entire file for PII and credential exposures."""
    findings: list[Finding] = []
    for record in iter_records(path):
        findings.extend(scan_record(record, rules=rules))
    return findings
