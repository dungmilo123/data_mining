"""Make the shared `reading_priority` package and this model's `goal` package importable."""
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1]
for entry in (MODEL_DIR, MODEL_DIR.parents[1] / 'src'):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))
