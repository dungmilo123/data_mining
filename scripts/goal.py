"""Dispatcher for goal-mode fixed-protocol evaluation."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from reading_priority.goal.cli import main  # noqa: E402

if __name__ == '__main__':
    raise SystemExit(main())
