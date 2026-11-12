"""Score ranking fine-tune variants (scripts/finetune_rank.py --tag T -> artifacts/oof/ft_rank_<T>_oof.npy)
inside the v3a blend, with the cross-fit protocol of reading_priority.crossfit.

Every ranking component is calibrated exactly as ft_rank in the v3a container (z-score per fold,
then a linear map fitted on the other folds: crossfit.calibrate_oof). Baseline components keep
their v1 weights (ridge 1, svr 0.5, knn 0.5, logit 0.5); non-papers are pushed down (combine()).

Configurations, for every component name V given on the command line:
    v3a              ft_rank 2.5 (reference)
    V                V replaces ft_rank at weight 2.5
    V+ft_rank        V 1.25 + ft_rank 1.25
    --combo a,b,c    a, b, c at 2.5 / 3 each (repeatable)
    --add V:W        v3a plus V at weight W (ft_rank stays at 2.5; repeatable)
Weights of the same component are summed, so a configuration that names ft_rank twice equals v3a.

--ref v3c: the reference is v3c instead (ft_rank, ft_rank_s100, ft_rank_bges at 2.5 / 3 each, as
_submited_container/rank-ft-3avg_ensemble); then V+v3c = V 1.25 + the three at 1.25 / 3 each,
--add V:W = v3c plus V at weight W, and the bootstrap differences are vs v3c. Default: --ref v3a (unchanged).

A component name with the suffix ".raw" (e.g. ft_setfit.raw) loads artifacts/oof/<name>_oof.npy
without calibration, for components already on the 1-5 label scale (e.g. experiments/exp_setfit.py).

--boot N (default 100): paired bootstrap as in experiments/eval_rank.py --noise (rows resampled within each
fold, resample i drawn with rng [SEED, i], cutoff re-tuned on every resample). Prints the mean
difference to v3a +- SD and the win rate. Scores per resample are cached in
artifacts/oof/tmp_variants_boot_<hash>.npy (hash of the blended predictions: identical blends share a
file, a retrained component gets a new one). --boot 0 skips the bootstrap.

Usage:  uv run --frozen python experiments/eval_variants.py ft_rank_b2 ft_rank_bges [--combo ft_rank,ft_rank_b2] [--boot N]
        uv run --frozen python experiments/eval_variants.py --add ft_setfit.raw:1.0 --add ft_setfit:1.0
        uv run --frozen python experiments/eval_variants.py --ref v3c --add ft_llm_q06full:1.0 --boot 100
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority import crossfit as E  # noqa: E402

SEED = E.SEED
REF = "ft_rank"
W_RANK = 2.5
RAW = ".raw"  # name suffix: component used as stored (label scale), no calibrate_oof
# Reference blends (--ref): ranking parts added to the v1 weights.
REFS = {"v3a": [(REF, W_RANK)],
        "v3c": [(n, W_RANK / 3) for n in ("ft_rank", "ft_rank_s100", "ft_rank_bges")]}


def config(c, parts):
    """v1 weights plus the ranking components [(name, weight)], weights of equal names summed."""
    w = dict(c["meta"]["weights"]["v1"])
    for n, wt in parts:
        w[n] = w.get(n, 0.0) + wt
    return w


def add_component(c, name):
    """Load artifacts/oof/<name>_oof.npy as component `name`: calibrated (crossfit.calibrate_oof) by
    default, unchanged if `name` ends with RAW (then the file is <name without RAW>_oof.npy)."""
    if name in c["oof"]:
        return
    raw_scale = name.endswith(RAW)
    stem = name[:-len(RAW)] if raw_scale else name
    f = E.OOF / f"{stem}_oof.npy"
    if not f.exists():
        sys.exit(f"ERROR: {f} not found (run uv run --frozen python scripts/finetune_rank.py --tag ...)")
    raw = np.load(f)
    assert raw.shape == c["y"].shape and np.isfinite(raw).all(), name
    c["oof"][name] = raw if raw_scale else E.calibrate_oof(raw, c["y"], c["folds"])


def boot_scores(pred, c, n_boot):
    """Cross-fit score on resamples 0..n_boot-1 (experiments/eval_rank.py --noise resampling), cached per blend."""
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    h = hashlib.sha1(np.ascontiguousarray(pred, dtype=np.float64).tobytes()).hexdigest()[:10]
    f = E.OOF / f"tmp_variants_boot_{h}.npy"  # identical blends share one file
    rows = np.load(f).tolist() if f.exists() else []
    for i in range(len(rows), n_boot):
        rng = np.random.default_rng([SEED, i])
        idx = np.concatenate([rng.choice(np.where(folds == k)[0], int((folds == k).sum()), replace=True)
                              for k in np.unique(folds)])
        idx.sort()
        rows.append(E.crossfit_score(pred[idx], y[idx], folds[idx], ids[idx])[0])
        np.save(f, np.array(rows))
    return np.array(rows[:n_boot])


def score_table(c, configs):
    """Print one row per (label, parts) configuration; the first row is the reference of 'diff'.
    Returns {label: blended OOF prediction}."""
    y = c["y"]
    preds = {}
    print(f"{'config':<28} {'spearman':>8} {'auc>1':>7} {'crossfit':>8} {'Q':>7} {'R':>7} {'diff':>7}  per-fold scores")
    base = None
    for label, parts in configs:
        p = E.blend(c, config(c, parts))
        preds[label] = p
        s, q, r, pf = E.crossfit_score(p, y, c["folds"], c["ids_train"])
        base = s if base is None else base
        print(f"{label:<28} {spearmanr(p, y)[0]:8.4f} {roc_auc_score(y > 1, p):7.4f} {s:8.4f} {q:7.4f} "
              f"{r:7.4f} {s - base:+7.4f}  " + " ".join(f"{v:.4f}" for v in pf), flush=True)
    return preds


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="*", help="ranking components, e.g. ft_rank_b2")
    ap.add_argument("--combo", action="append", default=[], help="a,b,c: averaged at total weight 2.5")
    ap.add_argument("--add", action="append", default=[], help="NAME:W: v3a plus NAME at weight W")
    ap.add_argument("--boot", type=int, default=100, help="bootstrap resamples (0 = off)")
    ap.add_argument("--ref", choices=sorted(REFS), default="v3a", help="reference blend (default v3a)")
    args = ap.parse_args()

    t0 = time.time()
    c = E.load_rank()  # OOF cache + calibrated ft_rank
    ref, ref_parts = args.ref, REFS[args.ref]
    for n, _ in ref_parts:
        add_component(c, n)
    ref_tag = REF if ref == "v3a" else ref  # label of the half-half configs (v3a: unchanged "V+ft_rank")
    configs = [(ref, ref_parts)]
    for n in args.names:
        add_component(c, n)
        configs.append((n, [(n, W_RANK)]))
        configs.append((f"{n}+{ref_tag}", [(n, W_RANK / 2)] + [(m, wt / 2) for m, wt in ref_parts]))
    for combo in args.combo:
        names = [n for n in combo.split(",") if n]
        for n in names:
            add_component(c, n)
        configs.append(("+".join(names), [(n, W_RANK / len(names)) for n in names]))
    for spec in args.add:
        n, _, w = spec.rpartition(":")
        try:
            w = float(w)
        except ValueError:
            n = ""
        if not n:
            sys.exit(f"ERROR: --add {spec}: expected NAME:W (W a number, e.g. ft_rank_s100:1.0)")
        add_component(c, n)
        configs.append((f"{ref}+{n}@{w:g}", ref_parts + [(n, w)]))

    preds = score_table(c, configs)

    if args.boot > 0 and len(configs) > 1:
        print(f"\npaired bootstrap within folds, {args.boot} resamples (cutoff re-tuned on each):", flush=True)
        base = boot_scores(preds[ref], c, args.boot)
        print(f"  {ref:<28} mean={base.mean():.4f}  sd={base.std(ddof=1) if len(base) > 1 else 0:.4f}")
        for label, _ in configs[1:]:
            d = boot_scores(preds[label], c, args.boot) - base
            sd = d.std(ddof=1) if len(d) > 1 else 0.0
            print(f"  {label:<28} diff vs {ref}: mean={d.mean():+.4f} +- {sd:.4f}  "
                  f"wins {(d > 0).mean():.1%} (ties {(d == 0).mean():.1%})", flush=True)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
