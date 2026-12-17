"""Rank-average blends of existing submission files (pure post-processing).

Each component's priorities become a score in [0, 1]: excluded rows (priority 0) get 0, the n
positive rows get (rank among positives, 1 = lowest ... n = highest, ties averaged) / n. The
blend score is the mean over components. The top K ids are selected (ties: ascending id as
text) and get distinct priorities 10*K/K ... 10*1/K; all others get 0.

Usage: uv run --frozen python experiments/blend_submissions.py
Outputs go to artifacts/experiments/ (never a submission: not locally validated).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reading_priority.data import EXPERIMENTS  # noqa: E402  (= ARTIFACTS/experiments; DM_ARTIFACTS overrides the root)

TEST = ROOT / "datasets" / "test.csv"

V2 = "_submited_container/mse-ft-minilm_ensemble/mse-ft-minilm_ensemble.csv"
PAST = ["submissions/0.66989.csv", "submissions/0.66303.csv", "submissions/0.65882.csv"]

# output file in EXPERIMENTS -> (component paths, K or None = round(mean of components' positive counts))
BLENDS = {
    "submission_blend4.csv": ([V2] + PAST, None),
    "submission_blend4_k418.csv": ([V2] + PAST, 418),
    "submission_blend3_past.csv": (PAST, None),
}
REPORT = [V2] + PAST  # components every output is compared against


def load(path, ids):
    """Priorities of one submission file, aligned to the test id order."""
    df = pd.read_csv(ROOT / path)
    assert list(df.columns) == ["id", "priority"], f"{path}: bad header {list(df.columns)}"
    assert df["id"].is_unique and set(df["id"]) == set(ids), f"{path}: ids differ from test.csv"
    p = df.set_index("id")["priority"].reindex(ids).to_numpy(dtype=float)
    assert np.isfinite(p).all() and (p >= 0).all(), f"{path}: invalid priorities"
    return p


def rank_score(p):
    """0 for excluded rows; average rank among positives / number of positives otherwise."""
    s = np.zeros(len(p))
    pos = p > 0
    s[pos] = pd.Series(p[pos]).rank(method="average").to_numpy() / pos.sum()
    return s


def blend(ids, comps, k):
    score = np.mean([rank_score(p) for p in comps], axis=0)
    if k is None:
        k = int(round(np.mean([(p > 0).sum() for p in comps])))
    # best first: blend score descending, then id as text ascending
    order = sorted(range(len(ids)), key=lambda i: (-score[i], str(ids[i])))
    prio = np.zeros(len(ids))
    for j, i in enumerate(order[:k]):
        prio[i] = 10.0 * (k - j) / k
    return prio, k


def check(ids, prio, k):
    assert len(prio) == len(ids) == 596 and len(set(ids)) == 596
    assert np.isfinite(prio).all() and (prio >= 0).all() and (prio <= 10).all()
    pos = prio[prio > 0]
    assert len(pos) == k, f"{len(pos)} positives, expected {k}"
    assert len(np.unique(pos)) == k, "positive priorities are not distinct"
    assert pos.max() == 10.0


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def jaccard(a, b):
    a, b = a > 0, b > 0
    return float((a & b).sum() / (a | b).sum())


def main():
    ids = pd.read_csv(TEST)["id"].tolist()
    comp = {path: load(path, ids) for path in REPORT}
    for path, p in comp.items():
        print(f"{path}: {(p > 0).sum()} positive")

    for out, (paths, k) in BLENDS.items():
        prio, k = blend(ids, [comp[p] for p in paths], k)
        check(ids, prio, k)
        df = pd.DataFrame({"id": ids, "priority": prio})
        assert list(df.columns) == ["id", "priority"]
        EXPERIMENTS.mkdir(parents=True, exist_ok=True)
        df.to_csv(EXPERIMENTS / out, index=False)

        print(f"\n{EXPERIMENTS / out}: K = {k}, components = {len(paths)}")
        for path in REPORT:
            tag = "" if path in paths else "  (not in blend)"
            print(f"  vs {path:<26} Jaccard {jaccard(prio, comp[path]):.3f}  "
                  f"Spearman {spearman(prio, comp[path]):.3f}{tag}")
        v2 = comp[V2] > 0
        sel = prio > 0
        print(f"  selects {(sel & ~v2).sum()} ids that v2 excludes, "
              f"excludes {(~sel & v2).sum()} ids that v2 selects")


if __name__ == "__main__":
    main()
