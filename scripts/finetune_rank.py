"""Ranking-loss (pairwise) fine-tune of the MiniLM title model: OOF and full-train test predictions in
artifacts/oof/. Same flags and outputs as the library entry point reading_priority.rankloss.main
(see its docstring): --smoke, --test, --tag T, --model, --seed-offset S, --boundary B, --text full,
--freeze N.

Usage:  uv run --frozen python scripts/finetune_rank.py            (1 process, DM_THREADS threads, default 4)
        uv run --frozen python scripts/finetune_rank.py --test     (full-train fit only -> artifacts/oof/ft_rank_test.npy)
        uv run --frozen python scripts/finetune_rank.py --tag s100 --seed-offset 100 [--test]
        uv run --frozen python scripts/finetune_rank.py --tag bges --model BAAI/bge-small-en-v1.5 [--test]
"""
import os
import sys
from pathlib import Path

THREADS = int(os.environ.get("DM_THREADS", 4))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(THREADS)  # before numpy / torch are imported

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority.rankloss import main  # noqa: E402

if __name__ == "__main__":
    main()
