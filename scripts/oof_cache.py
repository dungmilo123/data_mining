"""Cache per-model out-of-fold and test predictions of the v1/v2 components in artifacts/oof/
(reading_priority.oof; resumable: finished components and single fits are skipped).

Usage:  uv run --frozen python scripts/oof_cache.py      (DM_WORKERS, at most 2 are used; DM_THREADS)
Then:   uv run --frozen python scripts/eval_blend.py
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("DM_WORKERS", "2")  # other jobs may be running on this machine
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority.oof import build  # noqa: E402

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    build()
