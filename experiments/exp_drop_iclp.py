"""Baseline members refit without the iclp training rows (the test set has no iclp); scored on non-iclp rows (no LLM).

For each seed-0 fold k the baseline Ensemble (ridge, SVR, kNN, logit; reading_priority.baseline, unchanged settings)
is refit on the other folds' rows minus the iclp rows and predicts fold k. The ranking fine-tunes of v3c are kept as
cached (trained with iclp; refitting them is too slow on CPU). Both blends use the v3c weights. Scores: cross-fit on
the non-iclp rows with the cutoff tuned on non-iclp rows (as experiments/eval_noniclp.py), plus a paired bootstrap on
those rows. Control: the fold-0 refit WITH iclp must reproduce the cached baseline OOF parts.

Usage:  DM_THREADS=2 uv run --frozen python experiments/exp_drop_iclp.py [--boot 100]
"""
import argparse
import os
import sys
import time
from pathlib import Path

THREADS = os.environ.get("DM_THREADS", "2")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = THREADS

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from reading_priority import baseline as B  # noqa: E402
import v3c_harness as H  # noqa: E402

BASE = ("ridge", "svr", "knn", "logit")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boot", type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()
    c, v3c, _ = H.load_v3c()
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    tr, _, emb = B.load()
    assert (tr["id"].astype(str).to_numpy() == ids).all() and (tr["Label"].to_numpy() == y).all()
    non = (tr["venue"] != "iclp").to_numpy()

    # control: fold 0 refit with iclp reproduces the cache
    a, b = np.where(folds != 0)[0], np.where(folds == 0)[0]
    parts = B.Ensemble(emb).fit(tr.iloc[a], y[a]).predict_parts(tr.iloc[b])
    dmax = max(float(np.abs(parts[n] - c["oof"][n][b]).max()) for n in BASE)
    cmin = min(float(np.corrcoef(parts[n], c["oof"][n][b])[0, 1]) for n in BASE)
    print(f"control fold 0 with iclp: max |refit - cache| = {dmax:.2e}, min corr {cmin:.7f}", flush=True)
    # logit (lbfgs) differs by up to ~1e-2 with the BLAS thread count; ridge/svr/knn agree to < 1e-5
    assert dmax < 0.05 and cmin > 0.9999, "refit does not reproduce the cached baseline parts"

    new = {n: np.empty(len(y)) for n in BASE}
    for k in range(5):
        a, b = np.where((folds != k) & non)[0], np.where(folds == k)[0]
        parts = B.Ensemble(emb).fit(tr.iloc[a], y[a]).predict_parts(tr.iloc[b])
        for n in BASE:
            new[n][b] = parts[n]
        print(f"fold {k}: fit on {len(a)} rows (no iclp) ({time.time() - t0:.0f}s)", flush=True)

    w = H.json.loads((H.CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
    alt = H.E.blend(dict(c, oof=dict(c["oof"], **new)), w, "oof")
    print("\nscored on non-iclp rows, cutoff tuned on non-iclp rows:")
    rows = {}
    for name, p in (("v3c", v3c), ("v3c, baseline without iclp", alt)):
        r = H.crossfit(p, y, folds, ids, score_mask=non, tune_mask=non)
        rows[name] = r
        print(f"  {name:<28} {r['score']:.4f} (Q {r['Q']:.4f} R {r['R']:.4f}) folds "
              + " ".join(f"{s:.4f}" for s in r["per_fold"]))
    for n in BASE:
        from scipy.stats import spearmanr
        print(f"  {n:<6} Spearman on non-iclp: cached {spearmanr(c['oof'][n][non], y[non])[0]:.4f}  "
              f"no-iclp {spearmanr(new[n][non], y[non])[0]:.4f}")
    if args.boot:
        ref = H.boot(v3c, y, folds, ids, args.boot, score_mask=non, tune_mask=non)
        d = H.boot(alt, y, folds, ids, args.boot, score_mask=non, tune_mask=non) - ref
        s = H.paired(d)
        print(f"paired bootstrap ({args.boot}, non-iclp rows): diff {s['mean']:+.4f} +- {s['sd']:.4f}, "
              f"wins {s['win']:.0%}")
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
