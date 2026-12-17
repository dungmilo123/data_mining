"""Evaluate single components and the v1 / v2 reference blends from the cached OOF predictions
(artifacts/oof/, built by scripts/oof_cache.py) with the cross-fit protocol of
reading_priority.crossfit (crossfit_score).

Prints, for every component and for the v1 and v2 blends of artifacts/oof/meta.json: OOF Spearman
with the label, AUC for label > 1 and the cross-fit score. All rows use baseline.combine(), so
non-papers are pushed down for single components as well.

Usage:  uv run --frozen python scripts/eval_blend.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from reading_priority.crossfit import OOF, blend, crossfit_score, load_cache  # noqa: E402


def report(name, pred, c):
    y = c["y"]
    s, q, r, per_fold = crossfit_score(pred, y, c["folds"], c["ids_train"])
    rho = spearmanr(pred, y)[0]
    auc = roc_auc_score(y > 1, pred)
    print(f"{name:<10} {rho:8.4f} {auc:7.4f} {s:8.4f} {q:7.4f} {r:7.4f}  "
          + " ".join(f"{v:.4f}" for v in per_fold), flush=True)


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    c = load_cache()
    print(f"cache: {OOF}  ({len(c['y'])} train rows, test predictions for {sorted(c['test'])})")
    print(f"{'model':<10} {'spearman':>8} {'auc>1':>7} {'crossfit':>8} {'Q':>7} {'R':>7}  per-fold scores")
    for n in c["meta"]["components"]:
        report(n, blend(c, {n: 1.0}), c)
    for n, w in c["meta"]["weights"].items():
        if set(w) <= set(c["oof"]):
            report(n, blend(c, w), c)
        else:
            print(f"{n:<10} skipped: components {sorted(set(w) - set(c['oof']))} not cached")
    print("weights: " + "  ".join(f"{n}={w}" for n, w in c["meta"]["weights"].items()))


if __name__ == "__main__":
    main()
