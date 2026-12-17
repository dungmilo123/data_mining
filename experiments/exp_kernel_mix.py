"""Kernel members beyond spec2ad, scored inside v3d on the three fold splits (42 / 1 / 2).

Members (precomputed kernels; every encoder's title embeddings L2-normalized, RBF gamma = 1 / (d * Var(train rows)),
kernels averaged over the encoders of the set; fitted per fold of each split, no test fit here):
    kmix_b0 / kmix_b05   SVR (C 3, eps 0.01) on the mean kernel of 7 encoders: SPECTER2 proximity + regression,
                         bge-large, e5-large, gte-large, mpnet, MiniLM; target (g + b [y>1]) / (1 + b)
    ksvc_spec2 / ksvc_mix  SVC (C 1) on y > 1 with the SPECTER2 mean kernel / the 7-encoder kernel; decision function
Each is calibrated with crossfit.calibrate_oof and added to v3d at weights 1 and 2. OOF scores are cached as
<split oof dir>/<name>_oof.npy.

Usage: uv run --frozen python experiments/exp_kernel_mix.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC, SVR

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3c_harness as H  # noqa: E402
from reading_priority import crossfit as E  # noqa: E402

ART = E.ROOT / "artifacts"
SPLITS = [ART / "oof"] + [ART / f"experiments/multiseed/art_fs{s}/oof" for s in (1, 2)]
WD = json.loads((E.ROOT / "_submited_container/rank-ft-3avg-bgel_ensemble/config.json").read_text())["weights"]
RANK = [n for n in WD if n.startswith("ft_")]
SPEC = ["specter2-proximity", "specter2-regression"]
MIX = SPEC + ["bge-large-en-v1.5", "e5-large-v2", "gte-large", "all-mpnet-base-v2", "all-MiniLM-L6-v2"]


def emb(name):
    e = np.load(ART / f"emb_{name}_title.npy").astype(np.float64)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def fold_kernels(X, folds, k):
    a, b = np.where(folds != k)[0], np.where(folds == k)[0]
    ka = kb = 0.0
    for x in X:
        g = 1.0 / (x.shape[1] * x[a].var())
        ka, kb = ka + rbf_kernel(x[a], x[a], gamma=g), kb + rbf_kernel(x[b], x[a], gamma=g)
    return a, b, ka / len(X), kb / len(X)


def members(y, folds, path):
    out = {}
    names = ["kmix_b0", "kmix_b05", "ksvc_spec2", "ksvc_mix"]
    if all((path / f"{n}_oof.npy").exists() for n in names):
        return {n: np.load(path / f"{n}_oof.npy") for n in names}
    X = {n: emb(n) for n in MIX}
    out = {n: np.empty(len(y)) for n in names}
    for k in np.unique(folds):
        for kset, tag in ((SPEC, "spec2"), (MIX, "mix")):
            a, b, ka, kb = fold_kernels([X[n] for n in kset], folds, k)
            if tag == "mix":
                g = (y[a] - 1) / 4.0
                for bn, bonus in (("b0", 0.0), ("b05", 0.5)):
                    t = (g + bonus * (g > 0)) / (1 + bonus)
                    out[f"kmix_{bn}"][b] = SVR(kernel="precomputed", C=3, epsilon=0.01).fit(ka, t).predict(kb)
            out[f"ksvc_{tag}"][b] = SVC(kernel="precomputed", C=1).fit(ka, y[a] > 1).decision_function(kb)
    for n, v in out.items():
        np.save(path / f"{n}_oof.npy", v)
    return out


def main():
    rows = {}
    for path in SPLITS:
        c = E.load_cache(path, components=[n for n in WD if n not in RANK])
        y, folds, ids = c["y"], c["folds"], c["ids_train"]
        for n in RANK:
            c["oof"][n] = E.calibrate_oof(np.load(path / f"{n}_oof.npy"), y, folds)
        for n, raw in members(y, folds, path).items():
            c["oof"][n] = E.calibrate_oof(raw, y, folds)
            rows.setdefault(f"{n} alone", []).append((H.crossfit(c["oof"][n], y, folds, ids)["score"],
                                                      spearmanr(raw, y)[0], roc_auc_score(y > 1, raw)))
        cfgs = {"v3d": {}}
        for n in ("kmix_b0", "kmix_b05", "ksvc_spec2", "ksvc_mix"):
            for w in (1.0, 2.0):
                cfgs[f"+{n}@{w:g}"] = {n: w}
        for t, cfg in cfgs.items():
            p = E.blend(c, {**WD, **cfg}, "oof")
            rows.setdefault(t, []).append((H.crossfit(p, y, folds, ids)["score"], spearmanr(p, y)[0],
                                           roc_auc_score(y > 1, p)))
        print("split done", path, flush=True)
    base = np.array(rows["v3d"])[:, 0]
    for t, r in rows.items():
        r = np.array(r)
        d = r[:, 0] - base
        print(f"{t:22s} S {' '.join(f'{v:.4f}' for v in r[:, 0])}  mean {r[:, 0].mean():.4f} dS {d.mean():+.4f} "
              f"min {d.min():+.4f}  rho {r[:, 1].mean():.4f} AUC {r[:, 2].mean():.4f}")


if __name__ == "__main__":
    main()
