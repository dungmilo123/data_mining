"""Compute and cache sentence embeddings of the paper titles (train + test) for the given Hugging Face
models (default: reading_priority.embed.EMB_MODELS, used by the baseline ensemble).

Usage:  uv run --frozen python scripts/embed.py [model_name ...]
Writes artifacts/emb_<short>_title.npy (train rows first, then test rows); existing files are reused.
Needs internet on the first run (~4 GB of models).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority.embed import main  # noqa: E402

if __name__ == "__main__":
    main()
