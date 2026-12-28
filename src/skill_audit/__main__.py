"""Allow running via `python -m skill_audit`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
