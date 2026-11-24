"""Shared helpers for experiments/exp_context.py and experiments/exp_cutoff_mc.py (no training, OOF cache only).

load_v3c()      the v3c blend exactly as _submited_container/rank-ft-3avg_ensemble (weights from its config.json,
                one crossfit.calibrate_oof / calibrate_test map per ranking component); read-only.
crossfit()      a vectorized, exact re-implementation of crossfit.crossfit_score (same folds, the same 298-row draws
                from the same rng calls, the same 71-point quantile grid of baseline.best_cutoff and argmax rule). The
                metric (metric.score) is evaluated for all cutoffs at once with cumulative sums. It accepts a
                pluggable cutoff rule and an optional mask of the rows that are scored. check_exact() asserts that it
                reproduces crossfit.crossfit_score.
boot()          the paired bootstrap of experiments/eval_variants.py (rows resampled within folds with rng [SEED, i],
                cutoff re-tuned on every resample); the v3c reference scores match its cached
                artifacts/oof/tmp_variants_boot_<hash>.npy (only read, never written here).

The order key is (pred descending, id as text ascending). It equals the metric's order of baseline.to_priority
values except for rows tied at the 1e-6 priority floor (pred within ~1e-7 of the cutoff), which check_exact() and the
bootstrap check confirm do not occur.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority import baseline as B  # noqa: E402
from reading_priority import crossfit as E  # noqa: E402

SEED = E.SEED
SPLIT = B.SPLIT_SIZE
GRID_Q = np.linspace(0.0, 0.7, 71)  # baseline.best_cutoff grid (quantiles of the tuning rows)
CONTAINER = E.ROOT / "_submited_container" / "rank-ft-3avg_ensemble"


def load_v3c(test=False):
    """Cache dict with the calibrated v3c ranking components; returns (c, oof blend, test blend or None)."""
    cfg = json.loads((CONTAINER / "config.json").read_text(encoding="utf-8"))
    rank, w = cfg["rank_components"], cfg["weights"]
    c = E.load_cache(components=[n for n in w if n not in rank])
    for n in rank:
        raw = np.load(E.OOF / f"{n}_oof.npy")
        c["oof"][n] = E.calibrate_oof(raw, c["y"], c["folds"])
        if test:
            c["test"][n] = E.calibrate_test(raw, np.load(E.OOF / f"{n}_test.npy"), c["y"], c["folds"])[0]
    return c, E.blend(c, w, "oof"), (E.blend(c, w, "test") if test else None)


def order_rank(pred, ids):
    """Rank of every row in the metric's order (pred descending, ties by id as text ascending)."""
    rk = np.empty(len(pred), int)
    rk[np.lexsort((np.asarray(ids).astype(str), -np.asarray(pred, float)))] = np.arange(len(pred))
    return rk


def curves(pred, y, rk, draws, ydraw=None):
    """Per draw (rows of `draws`), the sorted predictions and cumulative metric terms of every prefix.
    ydraw (same shape as draws): labels per draw element instead of y[draws] (Monte Carlo sampled labels)."""
    D = np.asarray(draws)
    srt = np.argsort(rk[D], axis=1)
    O = np.take_along_axis(D, srt, axis=1)
    ps = pred[O]
    ys = (y[O] if ydraw is None else np.take_along_axis(np.asarray(ydraw), srt, axis=1)).astype(float)
    wv = 1.0 / np.log2(np.arange(2, D.shape[1] + 2))
    return ps, np.cumsum(wv * (ys - 1) / 4, 1), np.cumsum(np.broadcast_to(wv, ys.shape), 1), np.cumsum(ys > 1, 1)


def metric_at(cv, cuts):
    """(F, Q, R) arrays of shape (len(cuts), n_draws): metric.score with rows pred > cut selected."""
    ps, cg, cw, cp = cv
    cuts = np.atleast_1d(np.asarray(cuts, float))
    M = (ps[None, :, :] > cuts[:, None, None]).sum(2)  # selected count per (cut, draw); ps is sorted descending
    n_worth = cp[:, -1][None, :]
    j = np.maximum(M - 1, 0)
    rows = np.arange(ps.shape[0])[None, :]
    q = np.where(M > 0, cg[rows, j] / cw[rows, j], 0.0)
    r = np.where(M > 0, cp[rows, j] / np.maximum(n_worth, 1), 0.0)
    ok = (M > 0) & (n_worth > 0)
    q, r = np.where(ok, q, 0.0), np.where(ok, r, 0.0)
    f = np.where((q > 0) & (r > 0), 2 * q * r / np.where(q + r > 0, q + r, 1.0), 0.0)
    return f, q, r


def draws_for(n, rng, n_draws):
    """The draws of baseline.split_score (all rows if n <= SPLIT)."""
    if n <= SPLIT:
        return np.arange(n)[None, :]
    return np.array([rng.choice(n, SPLIT, replace=False) for _ in range(n_draws)])


def split_score(ids, pred, y, cut, rng, n_draws=100):
    """== baseline.split_score: mean (score, Q, R) over the draws."""
    cv = curves(pred, y, order_rank(pred, ids), draws_for(len(ids), rng, n_draws))
    f, q, r = metric_at(cv, [cut])
    return np.array([f.mean(), q.mean(), r.mean()])


def tune_curve(ids, pred, y, seed=SEED):
    """(grid, mean F per grid cutoff) of baseline.best_cutoff."""
    grid = np.quantile(pred, GRID_Q)
    cv = curves(pred, y, order_rank(pred, ids), draws_for(len(ids), np.random.default_rng(seed), 100))
    return grid, metric_at(cv, grid)[0].mean(1)


def best_cutoff(ids, pred, y, seed=SEED):
    """== baseline.best_cutoff."""
    grid, vals = tune_curve(ids, pred, y, seed)
    return float(grid[int(np.argmax(vals))])


def eum_rule(A, a, b, k):
    """Standard rule: baseline.best_cutoff on the other folds' OOF rows."""
    return best_cutoff(A["ids"][a], A["pred"][a], A["y"][a])


def crossfit(pred, y, folds, ids, rule=eum_rule, score_mask=None, tune_mask=None, extra=None, n_draws=200):
    """crossfit.crossfit_score with a pluggable cutoff rule(A, a, b, k) -> cutoff (A: dict of the row arrays,
    a: tuning rows = other folds [& tune_mask], b: scored rows = fold k [& score_mask]).
    Returns dict(score, Q, R, per_fold, per_fold_QR, cuts, share) with share = selected share of the scored rows."""
    A = dict(pred=np.asarray(pred, float), y=np.asarray(y), folds=np.asarray(folds), ids=np.asarray(ids),
             **(extra or {}))
    sm = np.ones(len(pred), bool) if score_mask is None else np.asarray(score_mask, bool)
    tm = np.ones(len(pred), bool) if tune_mask is None else np.asarray(tune_mask, bool)
    rows, cuts, share = [], [], []
    for k in np.unique(A["folds"]):
        a = np.where((A["folds"] != k) & tm)[0]
        b = np.where((A["folds"] == k) & sm)[0]
        cut = rule(A, a, b, int(k))
        rows.append(split_score(A["ids"][b], A["pred"][b], A["y"][b], cut, np.random.default_rng(SEED + int(k)),
                                n_draws))
        cuts.append(float(cut))
        share.append(float((A["pred"][b] > cut).mean()))
    m = np.mean(rows, axis=0)
    return dict(score=float(m[0]), Q=float(m[1]), R=float(m[2]), per_fold=[float(r[0]) for r in rows],
                per_fold_QR=[[float(r[1]), float(r[2])] for r in rows], cuts=cuts, share=share)


def boot(pred, y, folds, ids, n_boot, rule=eum_rule, score_mask=None, tune_mask=None, extra=None):
    """Cross-fit scores on the eval_variants.py bootstrap resamples 0..n_boot-1."""
    pred, y, folds, ids = np.asarray(pred, float), np.asarray(y), np.asarray(folds), np.asarray(ids)
    out = []
    for i in range(n_boot):
        rng = np.random.default_rng([SEED, i])
        idx = np.concatenate([rng.choice(np.where(folds == k)[0], int((folds == k).sum()), replace=True)
                              for k in np.unique(folds)])
        idx.sort()
        sub = lambda v: None if v is None else np.asarray(v)[idx]  # noqa: E731
        ex = None if extra is None else {key: np.asarray(v)[idx] for key, v in extra.items()}
        out.append(crossfit(pred[idx], y[idx], folds[idx], ids[idx], rule, sub(score_mask), sub(tune_mask),
                            ex)["score"])
    return np.array(out)


def paired(d):
    """Summary of paired bootstrap differences."""
    d = np.asarray(d)
    return dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), win=float((d > 0).mean()), ties=float((d == 0).mean()))


def check_exact(pred, y, folds, ids, tol=1e-12):
    """Assert crossfit() == crossfit.crossfit_score() (score, Q, R, per fold)."""
    ref = E.crossfit_score(pred, y, folds, ids)
    got = crossfit(pred, y, folds, ids)
    diff = max(abs(ref[0] - got["score"]), abs(ref[1] - got["Q"]), abs(ref[2] - got["R"]),
               max(abs(u - v) for u, v in zip(ref[3], got["per_fold"])))
    assert diff < tol, f"fast harness differs from crossfit.crossfit_score by {diff}"
    return ref[0], diff


def v3c_boot_reference(pred, y, folds, ids, n_boot):
    """v3c bootstrap scores; checked against the eval_variants.py cache if that exists (read-only)."""
    import hashlib
    b = boot(pred, y, folds, ids, n_boot)
    h = hashlib.sha1(np.ascontiguousarray(pred, dtype=np.float64).tobytes()).hexdigest()[:10]
    f = E.OOF / f"tmp_variants_boot_{h}.npy"
    checked = None
    if f.exists():
        cached = np.load(f)[:n_boot]
        if len(cached) == n_boot:
            checked = float(np.abs(cached - b).max())
            assert checked < 1e-12, f"bootstrap differs from the eval_variants cache by {checked}"
    return b, checked
