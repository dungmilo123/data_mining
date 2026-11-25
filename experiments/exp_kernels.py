"""Two extra members on the frozen title embeddings (no LLM, no new dependency; ~1-2 min, < 0.5 GB RAM).

1. mkr: kernel ridge on the mean of one RBF kernel per encoder block (the six baseline embeddings,
   L2-normalised; gamma_b = 1 / median squared distance within the training fold), target = rating.
   alpha is chosen inside each training fold by exact leave-one-out (eigendecomposition) from a fixed grid.
2. pls_knn: PLS (32 components, fit on the training fold, stacked embeddings) -> distance-weighted kNN (k=25)
   in the PLS space (a supervised projection before kNN; the baseline kNN uses one raw embedding).
Each member is calibrated like the ranking members (crossfit.calibrate_oof) and added to v3c at weights 0.5 / 1.0.
Scores: seed-0 cross-fit (v3c_harness.crossfit) and paired bootstrap vs v3c (100 resamples, cutoff re-tuned).

Usage:  DM_THREADS=2 uv run --frozen python experiments/exp_kernels.py [--boot 100]
"""
import argparse
import json
import os
import sys
from pathlib import Path

THREADS = os.environ.get("DM_THREADS", "2")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = THREADS

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.cross_decomposition import PLSRegression  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from reading_priority import baseline as B  # noqa: E402
from reading_priority.embed import EMB_MODELS  # noqa: E402
import v3c_harness as H  # noqa: E402

ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0)


def sqd(A, Bm):
    return np.maximum((A * A).sum(1)[:, None] + (Bm * Bm).sum(1)[None, :] - 2 * A @ Bm.T, 0.0)


def mkr_oof(blocks, y, folds):
    out = np.empty(len(y))
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        Ka, Kb = 0.0, 0.0
        for X in blocks:
            Daa = sqd(X[a], X[a])
            g = 1.0 / np.median(Daa[np.triu_indices_from(Daa, 1)])
            Ka = Ka + np.exp(-g * Daa) / len(blocks)
            Kb = Kb + np.exp(-g * sqd(X[b], X[a])) / len(blocks)
        mu = y[a].mean()
        t = y[a] - mu
        lam, U = np.linalg.eigh(Ka)
        Ut = U.T @ t
        best = None
        for al in ALPHAS:
            h = lam / (lam + al)
            fit = U @ (h * Ut)
            hii = (U * U) @ h
            loo = np.mean(((t - fit) / (1 - hii)) ** 2)
            if best is None or loo < best[0]:
                best = (loo, al)
        coef = U @ (Ut / (lam + best[1]))
        out[b] = mu + Kb @ coef
        print(f"  mkr fold {k}: alpha {best[1]}", flush=True)
    return out


def pls_knn_oof(X, y, folds, n_comp=32, k_nn=25):
    out = np.empty(len(y))
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        pls = PLSRegression(n_components=n_comp, scale=False).fit(X[a], y[a])
        Za, Zb = pls.transform(X[a]), pls.transform(X[b])
        out[b] = KNeighborsRegressor(k_nn, weights="distance").fit(Za, y[a]).predict(Zb)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boot", type=int, default=100)
    args = ap.parse_args()
    c, v3c, _ = H.load_v3c()
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    paper = np.asarray(c["is_paper_train"]).astype(bool)
    tr, _, emb = B.load()
    assert (tr["id"].astype(str).to_numpy() == ids).all()
    rows = tr["row"].to_numpy()
    blocks = [emb[m][rows].astype(np.float64) for m in EMB_MODELS]
    w = json.loads((H.CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
    ref = H.crossfit(v3c, y, folds, ids)
    print(f"v3c {ref['score']:.4f} folds " + " ".join(f"{s:.4f}" for s in ref["per_fold"]))
    rb = H.v3c_boot_reference(v3c, y, folds, ids, args.boot)[0] if args.boot else None

    def report(name, pred):
        r = H.crossfit(pred, y, folds, ids)
        line = (f"{name:<22} {r['score']:.4f} ({r['score'] - ref['score']:+.4f}) Q {r['Q']:.4f} R {r['R']:.4f} "
                f"fold d " + " ".join(f"{a - b:+.4f}" for a, b in zip(r["per_fold"], ref["per_fold"])))
        if args.boot:
            s = H.paired(H.boot(pred, y, folds, ids, args.boot) - rb)
            line += f" | boot {s['mean']:+.4f} +- {s['sd']:.4f} wins {s['win']:.0%}"
        print(line, flush=True)

    members = {"mkr": mkr_oof(blocks, y, folds), "pls_knn": pls_knn_oof(np.hstack(blocks), y, folds)}
    for tag, raw in members.items():
        cal = H.E.calibrate_oof(raw, y, folds)
        print(f"{tag}: Spearman {spearmanr(raw, y)[0]:.4f} (ridge {spearmanr(c['oof']['ridge'], y)[0]:.4f}, "
              f"svr {spearmanr(c['oof']['svr'], y)[0]:.4f}, knn {spearmanr(c['oof']['knn'], y)[0]:.4f}); "
              f"corr with svr {np.corrcoef(raw, c['oof']['svr'])[0, 1]:.3f}, with v3c {np.corrcoef(cal, v3c)[0, 1]:.3f}")
        report(f"{tag} alone", B.combine({tag: cal}, {tag: 1.0}, {"is_paper": paper}))
        for wt in (0.5, 1.0):
            pool = dict(c["oof"], **{tag: cal})
            ww = dict(w, **{tag: wt})
            report(f"v3c + {tag}@{wt}", B.combine({n: pool[n] for n in ww}, ww, {"is_paper": paper}))


if __name__ == "__main__":
    main()
