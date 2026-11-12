"""Evaluate one cached title embedding (<artifacts>/emb_<model>_<field>.npy, reading_priority/embed.py format)
alone and on top of the v3c blend, with the cross-fit protocol (seed-0 folds, artifacts/oof/folds.npy).
Offline research: writes no submission.

1. Ridge (alpha RIDGE_ALPHA = 8, as the baseline's ridge) and RBF SVR (C 1, epsilon 0.3, gamma 'scale', as the
   baseline's SVR) on the embedding alone (no TF-IDF / metadata), out-of-fold on the 5 folds; predictions are
   on the label scale, so they enter blends uncalibrated, like the baseline components.
2. Per model: Spearman, AUC(y>1), cross-fit score alone (non-papers pushed down, baseline.combine), and the
   partial Spearman with the label given the v3c OOF blend (rank residuals, as experiments/exp_s2.py).
3. Cross-fit score of v3c plus the component at each weight in --weights (v3c total weight 5): emb_ridge,
   emb_svr, and both (each at w/2). The full grid is printed; picking its best entry is optimistic.
4. --grid: also Ridge alpha in GRID_ALPHA and SVR C in GRID_C (alone only), printed in full.
5. --boot N: paired bootstrap vs v3c for every --pick CONFIG (default ridge@1; CONFIG = ridge@W, svr@W or
   both@W from step 3), resampling as experiments/eval_variants.py (rows within folds, rng [SEED, i],
   cutoff re-tuned; its cache artifacts/oof/tmp_variants_boot_<hash>.npy is shared).

v3c is read from _submited_container/rank-ft-3avg_ensemble/config.json (read only): baseline OOF components
plus the three ranking fine-tunes, each calibrated with crossfit.calibrate_oof. Its cross-fit score is 0.6604.

Usage:  uv run --frozen python experiments/exp_emb.py emb_Qwen3-Embedding-4B_title.npy [--grid] [--boot 100 --pick ridge@1]
        (a bare name is looked up in the artifacts folder; DM_ARTIFACTS is honoured for the emb file and the OOF cache)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reading_priority import baseline as B  # noqa: E402
from reading_priority import crossfit as E  # noqa: E402
from reading_priority.data import ARTIFACTS, N_TEST, N_TRAIN  # noqa: E402
from eval_variants import boot_scores  # noqa: E402  (same resampling and cache as eval_variants.py)

V3C = ROOT / "_submited_container" / "rank-ft-3avg_ensemble" / "config.json"  # read only
RIDGE_ALPHA, SVR_C, SVR_EPS = 8.0, 1.0, 0.3  # baseline.Ensemble.fit
WEIGHTS = [0.25, 0.5, 1.0, 2.0]
GRID_ALPHA = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
GRID_C = [0.25, 0.5, 1.0, 2.0, 4.0]


def load_v3c():
    """v3c OOF components (calibrated ranking fine-tunes) and weights, as experiments/exp_s2.py (OOF only)."""
    cfg = json.loads(V3C.read_text(encoding="utf-8"))
    rank = list(cfg["rank_components"])
    c = E.load_cache(components=[n for n in cfg["weights"] if n not in rank])
    for n in rank:
        c["oof"][n] = E.calibrate_oof(np.load(E.OOF / f"{n}_oof.npy"), c["y"], c["folds"])
    return c, dict(cfg["weights"])


def partial_spearman(s, y, z):
    rs, ry, rz = rankdata(s), rankdata(y), rankdata(z)
    res = lambda v: v - np.polyval(np.polyfit(rz, v, 1), rz)  # noqa: E731
    return pearsonr(res(rs), res(ry))[0]


def oof_fit(make, X, y, folds):
    out = np.empty(len(y))
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        out[b] = make().fit(X[a], y[a]).predict(X[b])
    return out


def blend_with(c, w, extra):
    """baseline.combine of the v3c parts plus extra {name: (oof, weight)}."""
    parts, wts = dict(c["oof"]), dict(w)
    for n, (p, wt) in extra.items():
        parts[n], wts[n] = p, wts.get(n, 0.0) + wt
    return B.combine(parts, wts, {"is_paper": c["is_paper_train"]})


def row(label, p, c, base=None, extra=""):
    y = c["y"]
    s, q, r, pf = E.crossfit_score(p, y, c["folds"], c["ids_train"])
    d = "" if base is None else f"{s - base:+.4f}"
    print(f"  {label:<22} sp={spearmanr(p, y)[0]:.4f} auc={roc_auc_score(y > 1, p):.4f} score={s:.4f} "
          f"Q={q:.4f} R={r:.4f} {d:>7} {extra} folds " + " ".join(f"{v:.4f}" for v in pf), flush=True)
    return s


def resolve(arg):
    p = Path(arg)
    if not p.exists():
        p = Path(ARTIFACTS) / arg
    if not p.exists():
        sys.exit(f"ERROR: {arg} not found (also not in {ARTIFACTS})")
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("emb", help="emb_<model>_<field>.npy (path, or a name in the artifacts folder)")
    ap.add_argument("--weights", type=float, nargs="+", default=WEIGHTS, help="weights added to v3c")
    ap.add_argument("--grid", action="store_true", help="also a small fixed Ridge alpha / SVR C grid (alone)")
    ap.add_argument("--boot", type=int, default=0, help="bootstrap resamples vs v3c (0 = off)")
    ap.add_argument("--pick", action="append", default=None, help="config for --boot, e.g. ridge@1 (repeatable)")
    args = ap.parse_args()
    t0 = time.time()
    path = resolve(args.emb)
    emb = np.load(path)
    assert emb.shape[0] == N_TRAIN + N_TEST and np.isfinite(emb).all(), emb.shape
    c, w = load_v3c()
    y, folds = c["y"], c["folds"]
    X = emb[:N_TRAIN].astype(np.float64)
    norms = np.linalg.norm(X, axis=1)
    print(f"{path.name}: shape {emb.shape}, row norms {norms.min():.3f}-{norms.max():.3f}; "
          f"folds {E.OOF / 'folds.npy'}", flush=True)
    v3c = E.blend(c, w)
    paper = c["is_paper_train"]

    def alone(p):
        return B.combine({"x": p}, {"x": 1.0}, {"is_paper": paper})

    print(f"\nreference and the embedding alone (ridge alpha {RIDGE_ALPHA:g}, SVR C {SVR_C:g} eps {SVR_EPS:g}); "
          f"partial = partial Spearman given the v3c OOF blend (95% noise band about +-{1.96 / np.sqrt(len(y)):.3f}):")
    base = row("v3c", v3c, c)
    comps = {"ridge": oof_fit(lambda: Ridge(alpha=RIDGE_ALPHA), X, y, folds),
             "svr": oof_fit(lambda: SVR(C=SVR_C, epsilon=SVR_EPS), X, y, folds)}
    for n, p in comps.items():
        row(f"emb_{n} alone", alone(p), c, base, f"partial={partial_spearman(p, y, v3c):+.4f}")

    if args.grid:
        print("\nfixed grid, embedding alone (all entries printed):")
        for a in GRID_ALPHA:
            p = oof_fit(lambda: Ridge(alpha=a), X, y, folds)
            row(f"ridge alpha={a:g}", alone(p), c, base, f"partial={partial_spearman(p, y, v3c):+.4f}")
        for C in GRID_C:
            p = oof_fit(lambda: SVR(C=C, epsilon=SVR_EPS), X, y, folds)
            row(f"svr C={C:g}", alone(p), c, base, f"partial={partial_spearman(p, y, v3c):+.4f}")

    print(f"\nv3c + component at weight W (v3c total weight {sum(w.values()):g}; full grid):")
    preds = {"v3c": v3c}
    for wt in args.weights:
        for label, extra in (("ridge", {"emb_ridge": (comps["ridge"], wt)}),
                             ("svr", {"emb_svr": (comps["svr"], wt)}),
                             ("both", {"emb_ridge": (comps["ridge"], wt / 2), "emb_svr": (comps["svr"], wt / 2)})):
            key = f"{label}@{wt:g}"
            preds[key] = blend_with(c, w, extra)
            row(f"v3c+{key}", preds[key], c, base)

    if args.boot > 0:
        picks = args.pick or ["ridge@1"]
        print(f"\npaired bootstrap within folds, {args.boot} resamples (cutoff re-tuned on each):", flush=True)
        ref = boot_scores(v3c, c, args.boot)
        print(f"  {'v3c':<22} mean={ref.mean():.4f}  sd={ref.std(ddof=1) if len(ref) > 1 else 0:.4f}")
        for key in picks:
            if key not in preds:
                print(f"  {key}: unknown config (choose from {', '.join(k for k in preds if k != 'v3c')})")
                continue
            d = boot_scores(preds[key], c, args.boot) - ref
            sd = d.std(ddof=1) if len(d) > 1 else 0.0
            print(f"  v3c+{key:<18} diff vs v3c: mean={d.mean():+.4f} +- {sd:.4f}  "
                  f"wins {(d > 0).mean():.1%} (ties {(d == 0).mean():.1%})", flush=True)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
