"""Unit tests for dataveil parsers and PII/secret detectors."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dataveil.detectors import luhn_check, preview_redact, scan_file, scan_text, shannon_entropy
from dataveil.parsers import discover_files, flatten_json, iter_records


class TestHelperAlgorithms(unittest.TestCase):
    def test_luhn_check_valid_and_invalid(self) -> None:
        self.assertTrue(luhn_check("4532-0151-1283-0366"))
        self.assertTrue(luhn_check("4111111111111111"))
        self.assertFalse(luhn_check("4532-0151-1283-0367"))
        self.assertFalse(luhn_check("0000-0000-0000-0000"))
        self.assertFalse(luhn_check("12345"))

    def test_shannon_entropy(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertEqual(shannon_entropy("aaaaaaaaaa"), 0.0)
        self.assertGreater(shannon_entropy("k9XmP2qL8vR4nT7wZ1bC"), 3.8)

    def test_preview_redact(self) -> None:
        self.assertEqual(preview_redact("alice@example.org"), "al***@example.org")
        self.assertEqual(preview_redact("123-45-6789"), "123***89")
        self.assertEqual(preview_redact("abc"), "***")


class TestDetectors(unittest.TestCase):
    def test_detects_pii_categories(self) -> None:
        # Use clearly synthetic values (not real credentials or people)
        sample = (
            "contact alice.smith@acme-corp.test ssn 123-45-6789 "
            "phone (415) 555-0199 card 4532-0151-1283-0366 ip 203.0.113.42"
        )
        findings = scan_text(sample)
        categories = {f.category for f in findings}
        self.assertIn("EMAIL", categories)
        self.assertIn("US_SSN", categories)
        self.assertIn("PHONE", categories)
        self.assertIn("CREDIT_CARD", categories)
        self.assertIn("IPV4", categories)

    def test_rejects_invalid_ssn_and_loopback_ip(self) -> None:
        findings = scan_text("ssn 000-12-3456 and 666-12-3456 ip 127.0.0.1")
        categories = {f.category for f in findings}
        self.assertNotIn("US_SSN", categories)
        self.assertNotIn("IPV4", categories)

    def test_detects_high_entropy_secret_and_skips_placeholder(self) -> None:
        placeholder = scan_text("api_key = your_api_key_placeholder_12345")
        self.assertEqual(placeholder, [])

        real_like = scan_text("api_key = K9mP2xQ7vL4nR8tW1bC6zY3fJ5hD0sA")
        self.assertEqual(len(real_like), 1)
        self.assertEqual(real_like[0].category, "GENERIC_SECRET")

        prefixed = scan_text("PROD_API_KEY=K9mP2xQ7vL4nR8tW1bC6zY3fJ5hD0sA")
        self.assertEqual(len(prefixed), 1)
        self.assertEqual(prefixed[0].category, "GENERIC_SECRET")

    def test_detects_aws_and_jwt_patterns(self) -> None:
        aws_candidate = "AKIA" + "IOSFODNN7EXAMPLE"
        jwt_candidate = (
            "eyJhbGciOiJIUzI1NiJ9."
            "eyJzdWIiOiJ1c2VyXzQyIn0."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        )
        findings = scan_text(f"key={aws_candidate} jwt={jwt_candidate}")
        categories = {f.category for f in findings}
        self.assertIn("AWS_ACCESS_KEY", categories)
        self.assertIn("JWT_TOKEN", categories)

    def test_deduplicates_overlapping_secret_spans(self) -> None:
        aws_candidate = "A" + "KIA9Z8X7C6V5B4N3M2Q"
        findings = scan_text(f"api_key={aws_candidate}")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].category, "AWS_ACCESS_KEY")


class TestParsers(unittest.TestCase):
    def test_flatten_nested_json(self) -> None:
        flat = flatten_json({"user": {"email": "a@b.io", "tags": ["ml", "sec"]}})
        self.assertEqual(flat["user.email"], "a@b.io")
        self.assertEqual(flat["user.tags[0]"], "ml")

    def test_scan_csv_and_jsonl_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = root / "users.csv"
            csv_path.write_text(
                "name,email,notes\nAlice,alice@corp.test,ok\nBob,bob@corp.test,ssn 123-45-6789\n",
                encoding="utf-8",
            )
            jsonl_path = root / "events.jsonl"
            jsonl_path.write_text(
                '{"user": {"phone": "415-555-0144"}}\n',
                encoding="utf-8",
            )
            (root / "image.png").write_bytes(b"\x89PNG\r\n")

            discovered = discover_files(root)
            self.assertEqual({p.name for p in discovered}, {"users.csv", "events.jsonl"})

            csv_records = list(iter_records(csv_path))
            self.assertEqual(len(csv_records), 2)
            csv_findings = scan_file(csv_path)
            self.assertEqual(len([f for f in csv_findings if f.category == "EMAIL"]), 2)
            self.assertEqual(len([f for f in csv_findings if f.category == "US_SSN"]), 1)

            jsonl_findings = scan_file(jsonl_path)
            self.assertEqual(len(jsonl_findings), 1)
            self.assertEqual(jsonl_findings[0].field_name, "user.phone")


if __name__ == "__main__":
    unittest.main()
