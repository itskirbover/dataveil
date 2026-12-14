# dataveil

[![CI](https://github.com/itskirbover/dataveil/actions/workflows/ci.yml/badge.svg)](https://github.com/itskirbover/dataveil/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](#installation)

**`dataveil`** is a small, zero-dependency, 100% offline CLI tool in pure Python for auditing and anonymizing machine learning datasets and text files before they are trained on, shared, or committed to Git.

It brings together **Software Engineering**, **Cybersecurity / Data Privacy**, and **Machine Learning** in one self-contained tool — no cloud APIs, no servers, and no third-party packages required.

---

## Why This Exists

When preparing CSV/JSONL training datasets, fine-tuning logs, or evaluation sets, two privacy failures happen constantly:

1. **Direct PII & Credential Leakage** — Emails, SSNs, phone numbers, payment cards, and API keys slip into text fields or prompt datasets. Naive regex scanners flag noisy mock/test fixtures (`alice@example.com`, `415-555-0199`) alongside real leaks.
2. **Quasi-Identifier Re-Identification** — Even after stripping names and emails, combinations of seemingly harmless columns like `(zip_code, age, gender)` can uniquely identify individuals (famous from Latanya Sweeney's k-anonymity research).

`dataveil` detects both, explains *why* each finding was scored the way it was, measures quantitative re-identification risk, and deterministically anonymizes datasets locally.

---

## Architecture

```text
  CSV / TSV / JSONL / JSON / Text
                │
                ▼
      ┌───────────────────┐
      │ Streaming Parsers │  (binary null-byte sniffing, nested JSON flattening)
      └─────────┬─────────┘
                │
        ┌───────┴───────────────────────────┐
        ▼                                   ▼
┌───────────────────────┐        ┌────────────────────────┐
│  Multi-Signal Scanner │        │ Privacy Risk Auditor   │
│  • Regex patterns     │        │ • Exact k-anonymity    │
│  • Luhn checksum      │        │ • Distinct l-diversity │
│  • Shannon entropy    │        │ • Uniqueness (k=1)     │
│  • Span deduplication │        │ • Prosecutor risk      │
└───────────┬───────────┘        └───────────┬────────────┘
            ▼                                │
┌───────────────────────┐                    │
│ Naive Bayes ML Filter │                    │
│ • Pure-Python MNB     │                    │
│ • Laplace smoothing   │                    │
│ • Per-feature log-odds│                    │
└───────────┬───────────┘                    │
            └───────────────┬────────────────┘
                            ▼
         ┌──────────────────────────────────────┐
         │  Reporters & Local Anonymizer        │
         │  • Text / JSON / Markdown / SARIF    │
         │  • Mask, HMAC-SHA256 Pseudonymize,   │
         │    Quasi-Identifier Generalization   │
         └──────────────────────────────────────┘
```

---

## Features

- **Zero dependencies & 100% offline**: Runs anywhere Python 3.10+ is installed; your datasets never leave your machine.
- **Multi-signal PII & credential detection**:
  - Emails, U.S. SSNs (with invalid area/group/serial filtering), North American/international phone numbers, IPv4 addresses (filtering loopback/unspecified), AWS access keys, GitHub tokens, JWTs, PEM private key headers.
  - **Luhn checksum** verification for payment cards (rejects random digit strings and repeated digits).
  - **Shannon entropy** verification (`H >= 3.3 bits/char`) for generic secret assignments (`PROD_API_KEY=...`, `client_secret=...`) while skipping placeholder tokens.
  - **Overlapping-span deduplication** so a single token isn't double-counted across rules.
- **Explainable Naive Bayes ML false-positive filter**:
  - From-scratch Multinomial Naive Bayes classifier with Laplace smoothing trained on contextual field/token signals.
  - Separates real production/dataset PII from unit tests, docs, and `example.com` / `555-` mock fixtures.
  - Outputs human-readable **per-feature log-odds** (e.g., `+1.78 entropy:high, +1.37 ctx:prod`) for every finding.
- **Quantitative tabular privacy auditing**:
  - Computes **k-anonymity**, **distinct l-diversity**, **uniqueness rate (`k=1`)**, and **worst-case / average prosecutor re-identification risk**.
  - Automatically suggests likely quasi-identifier and sensitive columns if omitted.
- **Deterministic local anonymization (`redact`)**:
  - `mask`: replaces detections with `[REDACTED:<CATEGORY>]`.
  - `pseudonymize`: deterministic **HMAC-SHA256** tokens (`EMAIL_a1b2c3d4e5f6`) using a local salt so ML tables remain joinable without raw PII.
  - `generalize`: buckets ages into 10-year bands (`28` -> `20-29`), truncates ZIP codes to 3-digit prefixes (`94107` -> `941**`), and truncates birth dates to year while redacting embedded PII.
  - Atomic temporary-file writes prevent partial corruption even when redacting in place.
- **CI-ready outputs**:
  - Export findings as **Text**, **JSON**, **Markdown**, or **SARIF 2.1.0** (compatible with GitHub Code Scanning).
  - Enforce policies in CI or pre-commit hooks via `--fail-on-findings` and `--fail-on-status fail|warn`.

---

## Installation

```bash
git clone https://github.com/itskirbover/dataveil.git
cd dataveil
python3 -m pip install --no-build-isolation --no-deps -e .
```

Or run directly without installing:

```bash
PYTHONPATH=src python3 -m dataveil --help
```

---

## Quickstart (Offline Demo)

Generate synthetic sample datasets (no real people or real credentials) and walk through the full workflow:

```bash
# 1. Create offline synthetic CSV, JSONL, and .env fixtures
dataveil demo --output-dir ./demo_data

# 2. Scan for PII & secrets with explainable ML false-positive filtering
dataveil scan ./demo_data

# 3. Export SARIF 2.1.0 for GitHub Code Scanning / IDE viewers
dataveil scan ./demo_data --format sarif --output report.sarif

# 4. Audit tabular re-identification risk (k-anonymity & l-diversity)
dataveil audit ./demo_data/patients_raw.csv \
  --quasi-ids zip_code,age,gender \
  --sensitive diagnosis

# 5. Anonymize PII and generalize quasi-identifiers
dataveil redact ./demo_data/patients_raw.csv \
  --output ./demo_data/patients_safe.csv \
  --mode generalize \
  --generalize-cols zip_code,age

# 6. Or pseudonymize deterministically with a local secret salt
dataveil redact ./demo_data/support_chat.jsonl \
  --output ./demo_data/support_chat_pseudo.jsonl \
  --mode pseudonymize \
  --salt "my-local-team-salt"
```

### Example Output

**`dataveil scan ./demo_data/service.env.sample`**:

```text
dataveil scan summary — 1 file(s) scanned, 2 finding(s)
  critical: 0 | high: 1 | medium: 0 | low: 1

[HIGH    ] DV-SEC-005 GENERIC_SECRET at demo_data/service.env.sample:4:14 -> K9m***sA (conf=0.96 | ml_p=0.96 (+1.78 entropy:high, +1.37 ctx:prod, -0.01 cat:generic_secret))
[LOW     ] DV-PII-005 IPV4 at demo_data/service.env.sample:5:11 -> 198***44 (conf=0.58 | ml_p=0.62 (+0.35 entropy:medium, -0.01 cat:ipv4))
```

*(Notice `PLACEHOLDER_API_KEY=your_api_key_placeholder_value` is filtered out automatically, and in `support_chat.jsonl`, the `unit_test_fixture` mock row with `alice@example.com` and `415-555-0199` is suppressed by the Naive Bayes context classifier while the `prod_support` row is flagged at `ml_p=1.00`.)*

**`dataveil audit ./demo_data/patients_raw.csv --quasi-ids zip_code,age,gender --sensitive diagnosis`**:

```text
dataveil privacy audit — demo_data/patients_raw.csv
  Status                 : FAIL
  Total rows             : 10
  Quasi-identifiers      : zip_code, age, gender
  Equivalence classes    : 8
  k-Anonymity (min k)    : 1 (target >= 5)
  Unique rows (k=1)      : 6 (60.0%)
  Worst prosecutor risk  : 100.0%
  Avg prosecutor risk    : 80.0%
  l-Diversity (diagnosis) : 1 (target >= 2)
```

---

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## Project Structure

```text
dataveil/
├── src/dataveil/
│   ├── models.py       # Typed Finding & DatasetRecord dataclasses
│   ├── parsers.py      # Streaming CSV/TSV/JSONL/JSON/text readers & binary sniffer
│   ├── detectors.py    # Regex, Luhn checksum, Shannon entropy & span deduplication
│   ├── ml_filter.py    # From-scratch Multinomial Naive Bayes with log-odds explanations
│   ├── privacy.py      # k-anonymity, l-diversity, uniqueness & prosecutor risk auditor
│   ├── redactor.py     # Masking, HMAC-SHA256 pseudonymization & QI generalization
│   ├── reporters.py    # Text, JSON, Markdown & SARIF 2.1.0 formatters
│   ├── synth.py        # Offline synthetic demo dataset generator
│   └── cli.py          # Command-line interface (scan, audit, redact, demo)
├── tests/              # Unit & integration test suite (unittest)
└── .github/workflows/  # Cross-version Python CI (3.10–3.13)
```

---

## License

MIT — see [LICENSE](LICENSE).
