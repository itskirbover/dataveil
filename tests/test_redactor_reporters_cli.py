"""Integration tests for redactor, reporters, synth generator, and CLI."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from dataveil.cli import main
from dataveil.redactor import generalize_value, pseudonymize_value, redact_file, redact_string
from dataveil.synth import generate_demo_dataset


class TestRedactor(unittest.TestCase):
    def test_mask_and_pseudonymize_modes(self) -> None:
        raw = "Email maya@clinic.org and ssn 234-56-7891"
        masked, count = redact_string(raw, mode="mask")
        self.assertEqual(count, 2)
        self.assertIn("[REDACTED:EMAIL]", masked)
        self.assertIn("[REDACTED:US_SSN]", masked)

        pseudo1, count1 = redact_string(raw, mode="pseudonymize", salt="team-secret")
        pseudo2, count2 = redact_string(raw, mode="pseudonymize", salt="team-secret")
        self.assertEqual(count1, 2)
        self.assertEqual(count2, 2)
        self.assertEqual(pseudo1, pseudo2)
        self.assertNotIn("maya@clinic.org", pseudo1)
        self.assertIn("EMAIL_", pseudo1)

        different_salt = pseudonymize_value("maya@clinic.org", "EMAIL", "other-salt")
        self.assertNotIn(different_salt, pseudo1)

    def test_generalize_value_helpers(self) -> None:
        self.assertEqual(generalize_value("age", "28"), "20-29")
        self.assertEqual(generalize_value("zip_code", "94107"), "941**")
        self.assertEqual(generalize_value("birth_date", "1999-05-14"), "1999")

    def test_redact_csv_generalize_improves_privacy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            generate_demo_dataset(root)
            src = root / "patients_raw.csv"
            dst = root / "patients_safe.csv"

            summary = redact_file(
                src,
                dst,
                mode="generalize",
                generalize_cols=["zip_code", "age"],
            )
            self.assertGreater(summary.replacements, 0)
            self.assertGreater(summary.generalized_cells, 0)
            content = dst.read_text(encoding="utf-8")
            self.assertNotIn("234-56-7891", content)
            self.assertNotIn("maya.patel@northstar-clinic.org", content)
            self.assertIn("941**", content)
            self.assertIn("20-29", content)

    def test_redact_structured_json_generalize_and_in_place_atomic_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "cohort.json"
            json_path.write_text(
                json.dumps(
                    [
                        {
                            "email": "maya@northstar-clinic.org",
                            "zip_code": "94107",
                            "age": 28,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            summary = redact_file(
                json_path,
                json_path,
                mode="generalize",
                generalize_cols=["zip_code", "age"],
            )
            self.assertEqual(summary.replacements, 1)
            self.assertEqual(summary.generalized_cells, 2)
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded[0]["email"], "[REDACTED:EMAIL]")
            self.assertEqual(loaded[0]["zip_code"], "941**")
            self.assertEqual(loaded[0]["age"], "20-29")


class TestCLIAndReporters(unittest.TestCase):
    def test_end_to_end_demo_scan_sarif_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            demo_dir = Path(tmpdir) / "demo"
            sarif_path = Path(tmpdir) / "report.sarif"
            md_path = Path(tmpdir) / "audit.md"
            safe_csv = Path(tmpdir) / "safe.csv"

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["demo", "--output-dir", str(demo_dir)]), 0)
            self.assertTrue((demo_dir / "patients_raw.csv").exists())

            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(["scan", str(demo_dir), "--format", "sarif", "--output", str(sarif_path)]),
                    0,
                )
            sarif = json.loads(sarif_path.read_text(encoding="utf-8"))
            self.assertEqual(sarif["version"], "2.1.0")
            self.assertGreater(len(sarif["runs"][0]["results"]), 0)

            audit_buf = io.StringIO()
            with redirect_stdout(audit_buf):
                self.assertEqual(
                    main(
                        [
                            "audit",
                            str(demo_dir / "patients_raw.csv"),
                            "--quasi-ids",
                            "zip_code,age,gender",
                            "--sensitive",
                            "diagnosis",
                            "--format",
                            "markdown",
                            "--output",
                            str(md_path),
                        ]
                    ),
                    0,
                )
            self.assertIn("Re-Identification Risk Audit", md_path.read_text(encoding="utf-8"))

            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(
                        [
                            "redact",
                            str(demo_dir / "patients_raw.csv"),
                            "--output",
                            str(safe_csv),
                            "--mode",
                            "generalize",
                            "--generalize-cols",
                            "zip_code,age",
                        ]
                    ),
                    0,
                )
            self.assertTrue(safe_csv.exists())

    def test_skips_binary_files_and_supports_ci_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            demo_dir = root / "demo"
            generate_demo_dataset(demo_dir)
            (demo_dir / "weights.dat").write_bytes(b"\x00\x01\x02binary-blob\x00")

            with redirect_stdout(io.StringIO()):
                code_scan_fail = main(["scan", str(demo_dir), "--fail-on-findings"])
            self.assertEqual(code_scan_fail, 1)

            with redirect_stdout(io.StringIO()):
                code_audit_fail = main(
                    [
                        "audit",
                        str(demo_dir / "patients_raw.csv"),
                        "--quasi-ids",
                        "zip_code,age,gender",
                        "--fail-on-status",
                        "fail",
                    ]
                )
            self.assertEqual(code_audit_fail, 1)

            self.assertEqual(main(["scan", str(root / "does_not_exist.csv")]), 2)


if __name__ == "__main__":
    unittest.main()
