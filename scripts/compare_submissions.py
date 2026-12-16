"""Compare two submission CSVs (id,priority), e.g. a fresh re-run with the committed container CSV.

Usage: uv run --frozen python scripts/compare_submissions.py A.csv B.csv
Prints the md5 of both files, the positives of each, the shared selections (priority > 0 in both),
the Spearman correlation of the priorities, whether the shared selections are in the same order,
and the number of rows that differ with their max abs difference. Exit code 0 (it only reports).
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr


def compare(a_path, b_path):
    a, b = pd.read_csv(a_path), pd.read_csv(b_path)
    assert list(a.columns) == list(b.columns) == ["id", "priority"], (list(a.columns), list(b.columns))
    m = a.merge(b, on="id", suffixes=("_a", "_b"), validate="one_to_one")
    assert len(m) == len(a) == len(b), "the files do not have the same ids"
    pa, pb = m["priority_a"], m["priority_b"]
    shared = (pa > 0) & (pb > 0)
    same_order = (m.loc[shared, "priority_a"].rank() == m.loc[shared, "priority_b"].rank()).all()
    diff = (pa - pb).abs()
    for p in (a_path, b_path):
        print(f"md5 {hashlib.md5(Path(p).read_bytes()).hexdigest()}  {p}")
    print(f"rows {len(m)}  positives A {int((pa > 0).sum())}  B {int((pb > 0).sum())}  shared {int(shared.sum())}  "
          f"only A {int(((pa > 0) & ~(pb > 0)).sum())}  only B {int((~(pa > 0) & (pb > 0)).sum())}")
    print(f"spearman {spearmanr(pa, pb).correlation:.6f}  shared selections in the same order: {bool(same_order)}")
    print(f"rows differing {int((diff > 0).sum())}  max abs diff {diff.max():.3g}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    compare(sys.argv[1], sys.argv[2])
