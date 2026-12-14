"""Allow running dataveil via `python -m dataveil`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
