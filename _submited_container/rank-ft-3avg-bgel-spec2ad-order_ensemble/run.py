"""Entry point for the rank-ft-3avg-bgel-spec2ad-order_ensemble submission (v3h, candidate).

With no arguments: build rank-ft-3avg-bgel-spec2ad-order_ensemble.csv in this folder from config.json and the
artifacts/oof/ cache, and validate it. Other command: score; --out PATH writes the CSV elsewhere (see --help).
"""
from __future__ import annotations

import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR.parents[1] / "src"))
sys.path.insert(0, str(MODEL_DIR))

from rank_ft3ko.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], MODEL_DIR))
