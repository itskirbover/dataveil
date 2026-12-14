"""Unit tests for the Naive Bayes ML context classifier and privacy metrics."""

from __future__ import annotations

import unittest

from dataveil.detectors import scan_text
from dataveil.ml_filter import ContextNaiveBayesClassifier
from dataveil.privacy import (
    audit_reidentification,
    suggest_quasi_identifiers,
    suggest_sensitive_column,
)


class TestContextNaiveBayesClassifier(unittest.TestCase):
    def setUp(self) -> None:
        self.model = ContextNaiveBayesClassifier.default()

    def test_distinguishes_production_pii_from_mock_fixture(self) -> None:
        prod_prob, prod_reasons = self.model.predict(
            category="EMAIL",
            field_name="customer_email",
            context_text="prod checkout billing customer receipt",
            matched_text="sara.lin@northstar-retail.io",
        )
        mock_prob, mock_reasons = self.model.predict(
            category="EMAIL",
            field_name="mock_user",
            context_text="unit test fixture readme documentation sample",
            matched_text="alice@example.com",
        )
        self.assertGreater(prod_prob, 0.75)
        self.assertLess(mock_prob, 0.30)
        self.assertGreater(len(prod_reasons), 0)
        self.assertGreater(len(mock_reasons), 0)

    def test_score_finding_attaches_ml_metadata(self) -> None:
        findings = scan_text("customer billing card 4532-0151-1283-0366", field_name="card_number")
        self.assertEqual(len(findings), 1)
        scored = self.model.score_finding(findings[0], "prod checkout billing card")
        self.assertIsNotNone(scored.ml_score)
        self.assertGreater(scored.ml_score or 0.0, 0.7)
        self.assertTrue(len(scored.ml_explanation) > 0)


class TestPrivacyMetrics(unittest.TestCase):
    def test_k_anonymity_and_l_diversity_exact_values(self) -> None:
        rows = [
            {"zip_code": "94107", "age": "28", "diagnosis": "flu"},
            {"zip_code": "94107", "age": "28", "diagnosis": "asthma"},
            {"zip_code": "94107", "age": "28", "diagnosis": "flu"},
            {"zip_code": "10001", "age": "45", "diagnosis": "diabetes"},
            {"zip_code": "10001", "age": "45", "diagnosis": "diabetes"},
            {"zip_code": "60601", "age": "62", "diagnosis": "hypertension"},
        ]
        report = audit_reidentification(
            rows,
            ["zip_code", "age"],
            sensitive_column="diagnosis",
            k_threshold=3,
            l_threshold=2,
        )
        self.assertEqual(report.total_rows, 6)
        self.assertEqual(report.equivalence_class_count, 3)
        self.assertEqual(report.k_anonymity, 1)
        self.assertEqual(report.l_diversity, 1)
        self.assertEqual(report.unique_row_count, 1)
        self.assertAlmostEqual(report.uniqueness_rate, 1 / 6, places=4)
        self.assertAlmostEqual(report.average_prosecutor_risk, 3 / 6, places=4)
        self.assertEqual(report.status, "FAIL")

    def test_passing_k_anonymity_and_l_diversity(self) -> None:
        rows = [
            {"zip_prefix": "941**", "age_band": "20-29", "diagnosis": "flu"},
            {"zip_prefix": "941**", "age_band": "20-29", "diagnosis": "asthma"},
            {"zip_prefix": "941**", "age_band": "20-29", "diagnosis": "migraine"},
            {"zip_prefix": "100**", "age_band": "40-49", "diagnosis": "diabetes"},
            {"zip_prefix": "100**", "age_band": "40-49", "diagnosis": "asthma"},
            {"zip_prefix": "100**", "age_band": "40-49", "diagnosis": "flu"},
        ]
        report = audit_reidentification(
            rows,
            ["zip_prefix", "age_band"],
            sensitive_column="diagnosis",
            k_threshold=3,
            l_threshold=2,
        )
        self.assertEqual(report.k_anonymity, 3)
        self.assertEqual(report.l_diversity, 3)
        self.assertEqual(report.unique_row_count, 0)
        self.assertEqual(report.status, "PASS")

    def test_column_inference_helpers(self) -> None:
        cols = ["record_id", "zip_code", "age", "gender", "diagnosis"]
        qids = suggest_quasi_identifiers(cols)
        self.assertEqual(qids, ["zip_code", "age", "gender"])
        sens = suggest_sensitive_column(cols, exclude=set(qids))
        self.assertEqual(sens, "diagnosis")

    def test_empty_dataset_and_missing_columns_are_handled_safely(self) -> None:
        empty_report = audit_reidentification([], ["zip_code", "age"])
        self.assertEqual(empty_report.total_rows, 0)
        self.assertEqual(empty_report.k_anonymity, 0)
        self.assertEqual(empty_report.status, "WARN")

        with self.assertRaises(ValueError):
            audit_reidentification([{"zip_code": "94107"}], [])

        with self.assertRaises(ValueError):
            audit_reidentification([{"zip_code": "94107"}], ["nonexistent_col"])

        with self.assertRaises(ValueError):
            audit_reidentification(
                [{"zip_code": "94107"}],
                ["zip_code"],
                sensitive_column="missing_sensitive",
            )


if __name__ == "__main__":
    unittest.main()
