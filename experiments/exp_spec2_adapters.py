"""SPECTER2 adapter kernel SVR as a member of v3d (idea from the other team's repo, own implementation).

Embeddings: scripts/embed_specter2_adapters.py (artifacts/emb_specter2-{proximity,regression}_title.npy), L2
normalized here. Kernel: RBF per adapter with gamma = 1 / (d * Var(train vectors)), averaged over the chosen
adapters. Target: g = (y - 1) / 4, plus a bonus for y > 1: (g + b * [y > 1]) / (1 + b). SVR(kernel="precomputed",
C, epsilon=0.01). Fitted on our seed-42 folds and on the full train for test; cached as
artifacts/oof/spec2ad_<variant>_{oof,test}.npy and used as calibrated ranking components (crossfit.calibrate_oof).

Variants (pre-declared, small): kernel in {mean, prox, regr} x bonus in {0, 0.5}, C = 3. Each is scored inside v3d
at weights 1 and 2; --boot N runs the paired bootstrap vs v3d for every variant at both weights.

Usage: uv run --frozen python experiments/exp_spec2_adapters.py [--boot N]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3c_harness as H  # noqa: E402
from reading_priority import crossfit as E  # noqa: E402
from reading_priority.data import ARTIFACTS  # noqa: E402

KERNELS = {"mean": ("proximity", "regression"), "prox": ("proximity",), "regr": ("regression",)}
BONUS = {"b0": 0.0, "b05": 0.5}
C, EPS = 3.0, 0.01


def load_emb():
    out = {}
    for a in ("proximity", "regression"):
        e = np.load(ARTIFACTS / f"emb_specter2-{a}_title.npy").astype(np.float64)
        out[a] = e / np.linalg.norm(e, axis=1, keepdims=True)
    return out


def kernels(emb, adapters, a, b):
    """Mean RBF kernel over adapters: (train x train, new x train); gamma from the train rows only."""
    ka = kb = 0.0
    for name in adapters:
        x = emb[name]
        g = 1.0 / (x.shape[1] * x[a].var())
        ka = ka + rbf_kernel(x[a], x[a], gamma=g)
        kb = kb + rbf_kernel(x[b], x[a], gamma=g)
    return ka / len(adapters), kb / len(adapters)


def fit_predict(ka, kb, y_a, bonus):
    g = (y_a - 1) / 4.0
    t = (g + bonus * (g > 0)) / (1 + bonus)
    return SVR(kernel="precomputed", C=C, epsilon=EPS).fit(ka, t).predict(kb)


def compute(y, folds):
    emb = load_emb()
    n_tr, n_all = len(y), len(emb["proximity"])
    for kn, adapters in KERNELS.items():
        parts = [(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(E.N_FOLDS)]
        parts.append((np.arange(n_tr), np.arange(n_tr, n_all)))
        ks = [kernels(emb, adapters, a, b) for a, b in parts]
        for bn, bonus in BONUS.items():
            name = f"spec2ad_{kn}_{bn}"
            if (E.OOF / f"{name}_test.npy").exists():
                continue
            oof = np.empty(n_tr)
            for (a, b), (ka, kb) in zip(parts[:-1], ks[:-1]):
                oof[b] = fit_predict(ka, kb, y[a], bonus)
            test = fit_predict(*ks[-1], y, bonus)
            np.save(E.OOF / f"{name}_oof.npy", oof)
            np.save(E.OOF / f"{name}_test.npy", test)
            print("wrote", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=0)
    args = ap.parse_args()
    from scipy.stats import spearmanr

    c, _, _ = H.load_v3c()
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    compute(y, folds)
    wd = json.loads((E.ROOT / "_submited_container/rank-ft-3avg-bgel_ensemble/config.json").read_text())["weights"]
    c["oof"]["ft_rank_bgel_f12"] = E.calibrate_oof(np.load(E.OOF / "ft_rank_bgel_f12_oof.npy"), y, folds)
    v3d = E.blend(c, wd, "oof")
    r0 = H.crossfit(v3d, y, folds, ids)
    print(f"v3d S {r0['score']:.4f}")
    names = [f"spec2ad_{k}_{b}" for k in KERNELS for b in BONUS]
    b0 = H.boot(v3d, y, folds, ids, args.boot) if args.boot else None
    for n in names:
        c["oof"][n] = E.calibrate_oof(np.load(E.OOF / f"{n}_oof.npy"), y, folds)
        line = f"{n:22s} alone S {H.crossfit(c['oof'][n], y, folds, ids)['score']:.4f} rho {spearmanr(c['oof'][n], y)[0]:.4f}"
        for w in (1.0, 2.0):
            p = E.blend(c, {**wd, n: w}, "oof")
            r = H.crossfit(p, y, folds, ids)
            worse = sum(u < v for u, v in zip(r["per_fold"], r0["per_fold"]))
            line += f" | @{w:g} S {r['score']:.4f} worse {worse}"
            if b0 is not None:
                d = H.paired(H.boot(p, y, folds, ids, args.boot) - b0)
                line += f" boot {d['mean']:+.4f}±{d['sd']:.4f} win {d['win']:.2f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
