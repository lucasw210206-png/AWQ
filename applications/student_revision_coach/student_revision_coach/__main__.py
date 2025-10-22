"""Entry point for `python -m student_revision_coach`."""

from .cli import main


if __name__ == "__main__":  # pragma: no cover - delegated to CLI tests
    raise SystemExit(main())
