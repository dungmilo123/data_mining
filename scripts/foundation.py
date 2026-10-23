#!/usr/bin/env python3
"""Repository entry point; run from the repository root with uv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
