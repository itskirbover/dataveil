# Contributing to dataveil

Contributions are welcome! `dataveil` is intentionally kept **zero-dependency** (Python 3.10+ standard library only) so anyone can audit datasets offline without installing heavy packages.

## Development Workflow

1. Fork or branch off `main` using a descriptive branch name (`feat/...`, `fix/...`, `docs/...`).
2. Keep each logical change or bug fix in its own small, focused commit.
3. Add unit or integration tests in `tests/` for every new detector, privacy metric, or edge-case fix.
4. Run the full test suite locally before opening a pull request:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Guidelines

- Never commit real personal data, real credentials, or private datasets — use synthetic fixtures only.
- Keep public functions typed with standard Python type annotations.
- Avoid introducing external runtime dependencies.
