"""Explainable Naive Bayes context classifier for reducing PII/secret false positives.

Built from scratch in pure Python (no scikit-learn or numpy required) using
Multinomial Naive Bayes with Laplace smoothing and per-feature log-odds
explanations so every confidence adjustment is auditable.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .detectors import shannon_entropy
from .models import Finding

TOKEN_RE = re.compile(r"[a-zA-Z]{2,24}")

RESERVED_DOMAINS = (
    "example.com",
    "example.org",
    "example.net",
    "localhost",
    "test.local",
    "invalid",
    "fake.com",
    "sample.org",
)


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """A labeled synthetic example for training the context classifier."""

    category: str
    field_name: str | None
    context_text: str
    matched_text: str
    is_true_positive: bool


def extract_features(
    *,
    category: str,
    field_name: str | None,
    context_text: str,
    matched_text: str,
) -> list[str]:
    """Convert a candidate finding + its surrounding context into interpretable tokens."""
    features: list[str] = [f"cat:{category.lower()}"]

    if field_name:
        for tok in TOKEN_RE.findall(field_name.lower()):
            features.append(f"field:{tok}")

    for tok in TOKEN_RE.findall(context_text.lower()):
        features.append(f"ctx:{tok}")

    lower_match = matched_text.lower()
    if any(dom in lower_match for dom in RESERVED_DOMAINS):
        features.append("signal:reserved_domain")

    if "555-" in matched_text or "555 " in matched_text:
        features.append("signal:fictional_555_phone")

    if any(word in lower_match for word in ("dummy", "mock", "sample", "test", "example", "fake")):
        features.append("signal:synthetic_literal")

    entropy = shannon_entropy(matched_text)
    if entropy >= 3.8:
        features.append("entropy:high")
    elif entropy <= 2.6:
        features.append("entropy:low")
    else:
        features.append("entropy:medium")

    return features


BUILTIN_TRAINING_DATA: tuple[TrainingExample, ...] = (
    # True positive examples (realistic production / dataset contexts)
    TrainingExample("EMAIL", "customer_email", "prod checkout customer email billing receipt", "j.rivera@northstar-retail.io", True),
    TrainingExample("EMAIL", "user.email", "signup account profile personal contact", "m.chen@pacifichealth.org", True),
    TrainingExample("EMAIL", "patient_contact", "hospital intake record primary physician", "elena.gomez@clinic-care.net", True),
    TrainingExample("US_SSN", "ssn", "employee payroll tax w2 verification record", "234-56-7891", True),
    TrainingExample("US_SSN", "tax_id", "patient intake insurance claim subscriber", "345-67-8912", True),
    TrainingExample("CREDIT_CARD", "card_number", "stripe payment billing invoice charge", "4532-0151-1283-0366", True),
    TrainingExample("CREDIT_CARD", "payment_pan", "checkout transaction cardholder authorization", "5425-2334-3010-9903", True),
    TrainingExample("PHONE", "phone_number", "customer support callback mobile verified", "415-829-3410", True),
    TrainingExample("PHONE", "emergency_contact", "hr employee directory home phone", "206-741-9920", True),
    TrainingExample("AWS_ACCESS_KEY", "aws_key", "prod deployment terraform credentials bucket", "A" + "KIA9Z8X7C6V5B4N3M2Q", True),
    TrainingExample("GITHUB_TOKEN", "github_token", "ci pipeline release deploy secret env", "g" + "hp_Q9wE8rT7yU6iO5pA4sD3fG2hJ1kL0zX9cV8b", True),
    TrainingExample("GENERIC_SECRET", "api_key", "production service auth header live bearer", "K9mP2xQ7vL4nR8tW1bC6zY3fJ5hD0sA", True),
    TrainingExample("JWT_TOKEN", "authorization", "prod session bearer cookie live user", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyXzk4MjEifQ.Q9wE8rT7yU6iO5pA4sD3fG2h", True),
    TrainingExample("IPV4", "client_ip", "auth login audit trail remote session", "198.51.100.44", True),
    # False positive / benign lookalike examples (docs, mocks, tests, fixtures)
    TrainingExample("EMAIL", "example_email", "readme documentation tutorial sample usage", "alice@example.com", False),
    TrainingExample("EMAIL", "mock_user", "unit test fixture synthetic dummy payload", "test.user@example.org", False),
    TrainingExample("EMAIL", "sample_contact", "placeholder demo template documentation", "noreply@sample.org", False),
    TrainingExample("PHONE", "test_phone", "unit test mock fixture fake directory", "415-555-0199", False),
    TrainingExample("PHONE", "build_version", "changelog release fixture mock sample", "800-555-0100", False),
    TrainingExample("US_SSN", "mock_ssn", "unit test synthetic fixture anonymized demo", "123-45-6789", False),
    TrainingExample("US_SSN", "order_ref", "readme example placeholder mock format", "111-22-3333", False),
    TrainingExample("CREDIT_CARD", "test_card", "sandbox stripe docs test card fixture", "4111-1111-1111-1111", False),
    TrainingExample("GENERIC_SECRET", "example_token", "docs readme mock fixture dummy test", "sample_dummy_test_token_0000", False),
    TrainingExample("AWS_ACCESS_KEY", "sample_key", "documentation tutorial readme example mock", "A" + "KIAIOSFODNN7EXAMPLE", False),
    TrainingExample("IPV4", "doc_ip", "readme example tutorial mock test fixture", "10.0.0.1", False),
    TrainingExample("JWT_TOKEN", "sample_jwt", "unit test docs example mock fixture", "eyJtest00000000.eyJmock00000000.dummy00000000", False),
)


class ContextNaiveBayesClassifier:
    """Multinomial Naive Bayes classifier returning probability + feature log-odds."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.pos_counts: Counter[str] = Counter()
        self.neg_counts: Counter[str] = Counter()
        self.pos_docs = 0
        self.neg_docs = 0
        self.pos_total_tokens = 0
        self.neg_total_tokens = 0
        self.vocab: set[str] = set()

    @classmethod
    def default(cls) -> ContextNaiveBayesClassifier:
        """Return a ready-to-use classifier fitted on built-in synthetic examples."""
        model = cls(alpha=1.0)
        model.fit(BUILTIN_TRAINING_DATA)
        return model

    def fit(self, examples: tuple[TrainingExample, ...] | list[TrainingExample]) -> None:
        """Train feature counts from labeled examples."""
        for ex in examples:
            feats = extract_features(
                category=ex.category,
                field_name=ex.field_name,
                context_text=ex.context_text,
                matched_text=ex.matched_text,
            )
            self.vocab.update(feats)
            if ex.is_true_positive:
                self.pos_docs += 1
                self.pos_counts.update(feats)
                self.pos_total_tokens += len(feats)
            else:
                self.neg_docs += 1
                self.neg_counts.update(feats)
                self.neg_total_tokens += len(feats)

    def predict(
        self,
        *,
        category: str,
        field_name: str | None,
        context_text: str,
        matched_text: str,
        top_k: int = 4,
    ) -> tuple[float, list[str]]:
        """Predict P(true_positive | context) and return top feature log-odds."""
        if self.pos_docs == 0 or self.neg_docs == 0:
            return 0.5, ["untrained_model"]

        vocab_size = max(1, len(self.vocab))
        prior_pos = self.pos_docs / (self.pos_docs + self.neg_docs)
        prior_neg = self.neg_docs / (self.pos_docs + self.neg_docs)
        log_odds = math.log(prior_pos / prior_neg)

        feats = extract_features(
            category=category,
            field_name=field_name,
            context_text=context_text,
            matched_text=matched_text,
        )

        contributions: list[tuple[float, str]] = []
        seen: set[str] = set()
        for feat in feats:
            if feat not in self.vocab or feat in seen:
                continue
            seen.add(feat)
            p_f_pos = (self.pos_counts[feat] + self.alpha) / (
                self.pos_total_tokens + self.alpha * vocab_size
            )
            p_f_neg = (self.neg_counts[feat] + self.alpha) / (
                self.neg_total_tokens + self.alpha * vocab_size
            )
            delta = math.log(p_f_pos / p_f_neg)
            log_odds += delta
            contributions.append((delta, feat))

        # Clamp log-odds for numerical stability before sigmoid
        clamped = max(-20.0, min(20.0, log_odds))
        prob = 1.0 / (1.0 + math.exp(-clamped))

        contributions.sort(key=lambda item: abs(item[0]), reverse=True)
        explanations = [f"{delta:+.2f} {feat}" for delta, feat in contributions[:top_k]]
        return prob, explanations

    def score_finding(self, finding: Finding, context_text: str) -> Finding:
        """Attach ML probability and feature explanations to a Finding and blend confidence."""
        prob, explanations = self.predict(
            category=finding.category,
            field_name=finding.field_name,
            context_text=context_text,
            matched_text=finding.matched_text,
        )
        finding.ml_score = prob
        finding.ml_explanation = explanations
        # Blend rule-based confidence (60%) with contextual ML probability (40%)
        finding.confidence = round(0.6 * finding.confidence + 0.4 * prob, 4)
        return finding
