"""Repository-local unittest bootstrap: make the shared `reading_priority` package importable.

Run everything (shared tests and, through test_containers.py, every container's tests):
    uv run --frozen python -m unittest discover -s tests -t . -v
"""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
