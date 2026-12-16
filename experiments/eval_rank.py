"""Evaluate blends of the v2 components with the ranking fine-tune (scripts/finetune_rank.py) from
the cached OOF predictions (artifacts/oof/), with the cross-fit protocol of reading_priority.crossfit.

Ranking scores are not on the 1-5 label scale, so they are calibrated without leakage
(reading_priority.crossfit.calibrate_oof):
  1. z-score within each fold (label-free; every fold's model has its own score scale),
  2. per fold, a linear map score -> label fitted only on the other folds' OOF rows.

Sections (all by default; pick with flags):
  --grid    weight grid (MSE fine-tune weight, ranking fine-tune weight), baseline at v1 weights
  --noise   paired bootstrap of the cross-fit score: v2 vs the (0, 2.5) and (1.5, 1.5) blends
            [--n-boot N (default 100)] [--max-new M resamples in this call; resumable]
  --cutoff  metric as a function of the share of papers selected, v2 OOF blend

Usage:  uv run --frozen python experiments/eval_rank.py [--grid] [--noise] [--cutoff]
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority import crossfit as E  # noqa: E402

B, SEED = E.B, E.SEED
GRID = [(2.5, 0.0), (0.0, 2.5), (1.25, 1.25), (1.5, 1.5), (2.0, 2.0), (2.5, 2.5), (1.0, 2.0), (2.0, 1.0)]
N_BOOT = 100
NOISE_BLENDS = [(2.5, 0.0), (0.0, 2.5), (1.5, 1.5)]  # first = v2, the reference
load = E.load_rank  # crossfit cache plus the calibrated ranking fine-tune as OOF component 'ft_rank'


def weights(c, w_ft, w_rank):
    w = dict(c["meta"]["weights"]["v1"])
    if w_ft:
        w["ft"] = w_ft
    if w_rank:
        w["ft_rank"] = w_rank
    return w


def grid(c):
    y = c["y"]
    ft, raw, cal = c["oof"]["ft"], c["ft_rank_raw"], c["oof"]["ft_rank"]
    print("raw component scores (no non-paper push):")
    for n, v in (("ft (MSE)", ft), ("ft_rank raw", raw), ("ft_rank calibrated", cal)):
        print(f"  {n:<19} spearman={spearmanr(v, y)[0]:.4f}  auc>1={roc_auc_score(y > 1, v):.4f}")
    print(f"  spearman(ft, ft_rank raw)={spearmanr(ft, raw)[0]:.4f}  calibrated={spearmanr(ft, cal)[0]:.4f}")
    print(f"{'w_ft':>5} {'w_rank':>6} {'spearman':>8} {'auc>1':>7} {'crossfit':>8} {'Q':>7} {'R':>7}  per-fold scores")
    for w_ft, w_rank in GRID:
        p = E.blend(c, weights(c, w_ft, w_rank))
        s, q, r, pf = E.crossfit_score(p, y, c["folds"], c["ids_train"])
        print(f"{w_ft:5.2f} {w_rank:6.2f} {spearmanr(p, y)[0]:8.4f} {roc_auc_score(y > 1, p):7.4f} "
              f"{s:8.4f} {q:7.4f} {r:7.4f}  " + " ".join(f"{v:.4f}" for v in pf), flush=True)


def _arg(flag, default):
    return int(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def noise(c):
    """Paired bootstrap: rows are resampled with replacement within each fold (fold sizes and the
    cross-fit structure are kept); every blend is scored with the full cross-fit protocol
    (cutoff re-tuned on the resampled other folds) on the same resample. Predictions are fixed,
    so this measures evaluation-sample noise only, not training (seed) noise.

    Resumable: resample i uses its own generator seeded with (SEED, i) and results are cached
    after every resample, so --max-new M splits the work over several short calls."""
    t0 = time.time()
    n_boot, max_new = _arg("--n-boot", N_BOOT), _arg("--max-new", 10 ** 9)
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    preds = [E.blend(c, weights(c, *w)) for w in NOISE_BLENDS]
    f = E.OOF / "tmp_noise_boot.npy"
    rows = np.load(f).tolist() if f.exists() else []
    stop = min(n_boot, len(rows) + max_new)
    for i in range(len(rows), stop):
        rng = np.random.default_rng([SEED, i])
        idx = np.concatenate([rng.choice(np.where(folds == k)[0], int((folds == k).sum()), replace=True)
                              for k in np.unique(folds)])
        idx.sort()
        rows.append([E.crossfit_score(p[idx], y[idx], folds[idx], ids[idx])[0] for p in preds])
        np.save(f, np.array(rows))
    r = np.array(rows)[:n_boot]
    print(f"bootstrap within folds, {len(r)}/{n_boot} resamples done ({time.time() - t0:.0f}s this call)")
    if len(r) < 2:
        return
    for j, w in enumerate(NOISE_BLENDS):
        line = f"  (ft, rank)={w}: mean={r[:, j].mean():.4f}  sd={r[:, j].std(ddof=1):.4f}"
        if j:
            d = r[:, j] - r[:, 0]
            line += (f"   paired diff vs v2: mean={d.mean():+.4f}  sd={d.std(ddof=1):.4f}  "
                     f"wins {(d > 0).mean():.1%} (ties {(d == 0).mean():.1%})")
        print(line)


def cutoff(c):
    """Score vs share selected (top share of the 2,494 OOF rows by v2 blend), each on 200 random
    298-row subsets (baseline.split_score, same subsets for every share)."""
    y, ids = c["y"], c["ids_train"]
    p = E.blend(c, weights(c, 2.5, 0.0))
    print(f"{'share':>6} {'score':>7} {'Q':>7} {'R':>7}")
    for share in np.arange(0.50, 0.801, 0.02):
        cut = np.quantile(p, 1 - share)
        s, q, r = B.split_score(ids, p, y, cut, np.random.default_rng(SEED), n_draws=200)
        print(f"{(p > cut).mean():6.1%} {s:7.4f} {q:7.4f} {r:7.4f}")
    cut = B.best_cutoff(ids, p, y, SEED)  # as the final cutoff of the containers' run.py
    print(f"best_cutoff on the full OOF blend: cutoff={cut:.3f}  share selected={(p > cut).mean():.1%}")
    shares = []
    for k in np.unique(c["folds"]):
        a, b = c["folds"] != k, c["folds"] == k
        ck = B.best_cutoff(ids[a], p[a], y[a], SEED)
        shares.append(f"{(p[b] > ck).mean():.1%}")
    print("cross-fit cutoffs (tuned on the other folds), share selected in each fold: " + " ".join(shares))


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return
    c = load()
    todo = [f for f in ("--grid", "--noise", "--cutoff") if f in sys.argv] or ["--grid", "--noise", "--cutoff"]
    for f in todo:
        print(f"\n== {f[2:]} ==", flush=True)
        {"--grid": grid, "--noise": noise, "--cutoff": cutoff}[f](c)


if __name__ == "__main__":
    main()
