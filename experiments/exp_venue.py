"""Experiment: venue-specific text effects for the ridge component, and an id-neighbour term.

New OOF components on the cached seed folds (artifacts/oof/folds.npy), saved as artifacts/oof/<name>_oof.npy:
  ridge_mt_lam<l>   multi-task ridge: shared weights + one weight vector per venue, i.e. features
                    [X, sqrt(l) * X * 1(venue = v) for every v]; l in LAMS. l = 0 is the plain ridge
                    (sanity check against the cached ridge_oof.npy, saved as ridge_mt_lam0).
  ridge_within      baseline ridge on venue-centred labels (training-fold venue means, added back).
  ridge_pervenue    one ridge per venue on that venue's training-fold rows; alpha from
                    ALPHA * {1, 3, 10} by an inner 3-fold split of those rows (lowest MSE).

Features are the baseline ridge's (baseline.Ensemble._feats: TF-IDF and one-hot fitted on the
training folds only). All ridges are solved exactly in the dual (kernel) form with an unpenalised
intercept: K(i, j) = x_i.x_j * (1 + l * 1[venue_i = venue_j]), centred on the training rows. The
baseline uses sklearn's iterative sparse_cg solver, so l = 0 matches it only up to solver tolerance.

Stages (every stage is resumable and stops starting new work after --budget seconds):
  --fit    fit the components fold by fold (artifacts/oof/tmp_venue_fold<k>.npz), then write *_oof.npy
  --eval   cross-fit scores of items 1-5 (artifacts/oof/tmp_venue_eval.json)
  --boot   paired bootstrap vs v2 (same resamples as experiments/eval_rank.py --noise) of the best
           variant of items 2-5 and the best of items 2-3 (artifacts/oof/tmp_venue_boot.npy)
  --report print the tables from the cached results

Usage:  uv run --frozen python experiments/exp_venue.py --fit | --eval | --boot | --report   [--budget 100] [--n-boot 100]
No torch is loaded: the embeddings must already be cached (scripts/embed.py).
"""
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
# reading_priority.baseline imports reading_priority.embed, which imports sentence_transformers/torch only to compute missing
# embeddings. They are cached here, so stub the two modules to keep torch out of memory.
for _name, _attr in (("sentence_transformers", "SentenceTransformer"), ("reading_priority.device", "get_device")):
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        setattr(_m, _attr, None)
        sys.modules[_name] = _m
sys.path.insert(0, str(ROOT / "src"))
from reading_priority import crossfit as E  # noqa: E402
from reading_priority.data import DATASETS  # noqa: E402

B, SEED, OOF = E.B, E.SEED, E.OOF
ALPHA = 8.0  # baseline ridge alpha (baseline.Ensemble.fit)
LAMS = [0.0, 0.25, 0.5, 1.0, 2.0]
ALPHA_MULT = [1.0, 3.0, 10.0]
NB_W = [0.25, 0.5, 1.0]
VENUES = ["lics", "cav", "kr", "iclp", "lpnmr"]
EVAL_F, BOOT_F = OOF / "tmp_venue_eval.json", OOF / "tmp_venue_boot.npy"
T0 = time.time()


def _arg(flag, default):
    return type(default)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


BUDGET = _arg("--budget", 100.0)


def lam_name(lam):
    return f"ridge_mt_lam{lam:g}"


NEW = [lam_name(l) for l in LAMS[1:]] + ["ridge_within", "ridge_pervenue"]


# ---------------------------------------------------------------- fitting
def kernel_ridge(K_aa, K_ba, y, alpha):
    """Exact ridge with unpenalised intercept in dual form (features centred on the training rows)."""
    n = len(y)
    col = K_aa.mean(0)
    Kc = K_aa - col[None, :] - col[:, None] + K_aa.mean()
    a = np.linalg.solve(Kc + alpha * np.eye(n), y - y.mean())
    return y.mean() + K_ba @ a - col @ a


def fit_fold(k, tr, emb, y, folds):
    a, b = np.where(folds != k)[0], np.where(folds == k)[0]
    ens = B.Ensemble(emb)
    Xa, _ = ens._feats(tr.iloc[a], fit=True)   # fitted on the training folds only
    Xb, _ = ens._feats(tr.iloc[b], fit=False)
    d = ens._E(tr.iloc[a]).shape[1]            # dense embedding columns come first in X_all
    Ea, Eb = ens._E(tr.iloc[a]).astype(np.float64), ens._E(tr.iloc[b]).astype(np.float64)
    assert abs(Xa[:3, :d].toarray() - Ea[:3]).max() < 1e-6
    Sa, Sb = Xa[:, d:], Xb[:, d:]
    G_aa = Ea @ Ea.T + (Sa @ Sa.T).toarray()
    G_ba = Eb @ Ea.T + (Sb @ Sa.T).toarray()
    va, vb = tr["venue"].to_numpy()[a], tr["venue"].to_numpy()[b]
    same_aa, same_ba = va[:, None] == va[None, :], vb[:, None] == va[None, :]
    ya = y[a].astype(float)
    out = {}
    for lam in LAMS:
        out[lam_name(lam)] = kernel_ridge(G_aa * (1 + lam * same_aa), G_ba * (1 + lam * same_ba), ya, ALPHA)
    # venue-centred labels: means from the training folds only
    vmean = {v: ya[va == v].mean() for v in np.unique(va)}
    ma, mb = np.array([vmean[v] for v in va]), np.array([vmean.get(v, ya.mean()) for v in vb])
    out["ridge_within"] = kernel_ridge(G_aa, G_ba, ya - ma, ALPHA) + mb
    # one ridge per venue, alpha by an inner 3-fold split of the venue's training-fold rows
    pv, chosen = np.full(len(b), np.nan), []
    for v in np.unique(vb):
        ia, ib = np.where(va == v)[0], np.where(vb == v)[0]
        K, yv = G_aa[np.ix_(ia, ia)], ya[ia]
        mse = np.zeros(len(ALPHA_MULT))
        for p, q in KFold(3, shuffle=True, random_state=SEED + k).split(ia):
            for j, m in enumerate(ALPHA_MULT):
                pred = kernel_ridge(K[np.ix_(p, p)], K[np.ix_(q, p)], yv[p], ALPHA * m)
                mse[j] += ((pred - yv[q]) ** 2).sum()
        m = ALPHA_MULT[int(np.argmin(mse))]
        chosen.append(f"{v}:{m:g}x")
        pv[ib] = kernel_ridge(K, G_ba[np.ix_(ib, ia)], yv, ALPHA * m)
    assert np.isfinite(pv).all()
    out["ridge_pervenue"] = pv
    print(f"fold {k} done ({time.time() - T0:.0f}s)  per-venue alpha: {' '.join(chosen)}", flush=True)
    return out


def fit():
    folds, y = np.load(OOF / "folds.npy"), np.load(OOF / "y.npy")
    todo = [k for k in np.unique(folds) if not (OOF / f"tmp_venue_fold{k}.npz").exists()]
    if todo:
        tr, _, emb = B.load()
        assert (tr["id"].to_numpy().astype(str) == np.load(OOF / "ids_train.npy")).all()
        assert (tr["Label"].to_numpy() == y).all()
        for k in todo:
            if time.time() - T0 > BUDGET:
                print("budget reached; rerun --fit to continue")
                return
            out = fit_fold(k, tr, emb, y, folds)
            tmp = OOF / f"tmp_venue_fold{k}.tmp.npz"
            np.savez(tmp, **out)
            tmp.replace(OOF / f"tmp_venue_fold{k}.npz")
    parts = {k: np.load(OOF / f"tmp_venue_fold{k}.npz") for k in np.unique(folds)}
    for n in [lam_name(0.0)] + NEW:
        oof = np.full(len(y), np.nan)
        for k, p in parts.items():
            oof[folds == k] = p[n]
        assert np.isfinite(oof).all()
        np.save(OOF / f"{n}_oof.npy", oof)
    ref, z = np.load(OOF / "ridge_oof.npy"), np.load(OOF / f"{lam_name(0.0)}_oof.npy")
    print(f"lam = 0 check vs cached ridge_oof: spearman={spearmanr(ref, z)[0]:.6f}  "
          f"pearson={np.corrcoef(ref, z)[0, 1]:.6f}  max|diff|={np.abs(ref - z).max():.4f}  "
          f"mean|diff|={np.abs(ref - z).mean():.4f}")


# ---------------------------------------------------------------- evaluation
def load():
    c = E.load_cache()
    for n in [lam_name(0.0)] + NEW:
        c["oof"][n] = np.load(OOF / f"{n}_oof.npy")
    tr = pd.read_csv(DATASETS / "train.csv")
    assert (tr["id"].to_numpy().astype(str) == c["ids_train"]).all()
    c["venue"], c["idnum"] = tr["venue"].to_numpy(), tr["id"].to_numpy().astype(np.int64)
    return c


def neighbour_resid(c, side=2):
    """Mean v2 OOF residual of the nearest rows by id (`side` below, `side` above) among train rows
    of the same venue that are NOT in the row's own fold."""
    w = c["meta"]["weights"]["v2"]
    raw = sum(v * c["oof"][n] for n, v in w.items()) / sum(w.values())  # before the non-paper push
    res, out = c["y"] - raw, np.zeros(len(raw))
    for i in range(len(raw)):
        cand = np.where((c["venue"] == c["venue"][i]) & (c["folds"] != c["folds"][i]))[0]
        dist = c["idnum"][cand] - c["idnum"][i]
        lo, hi = cand[dist < 0], cand[dist > 0]
        pick = np.concatenate([lo[np.argsort(-dist[dist < 0])[:side]], hi[np.argsort(dist[dist > 0])[:side]]])
        if len(pick):
            out[i] = res[pick].mean()
    return out


def variants(c, best3=None):
    """{row name: (item, OOF prediction with the non-paper push)}."""
    v2 = dict(c["meta"]["weights"]["v2"])
    V = {"v2": (0, E.blend(c, v2))}
    for n in ["ridge", lam_name(0.0)] + NEW:
        V[f"alone {n}"] = (1, E.blend(c, {n: 1.0}))
    for n in NEW:
        w = {k: x for k, x in v2.items() if k != "ridge"}
        V[f"v2 ridge->{n}"] = (2, E.blend(c, {**w, n: 1.0}))
    for n in NEW:
        V[f"v2 + {n}"] = (3, E.blend(c, {**v2, n: 1.0}))
    noknn = {k: x for k, x in v2.items() if k != "knn"}
    V["v2 - knn"] = (4, E.blend(c, noknn))
    if best3:
        V[f"v2 - knn + {best3}"] = (4, E.blend(c, {**noknn, best3: 1.0}))
    nb = neighbour_resid(c)
    for w in NB_W:
        V[f"v2 + {w:g}*nbres"] = (5, E.blend(c, v2) + w * nb)
    return V


def auc(yb, p):
    return float(roc_auc_score(yb, p)) if 0 < yb.sum() < len(yb) else float("nan")


def evaluate_one(c, item, pred):
    y = c["y"]
    s, q, r, pf = E.crossfit_score(pred, y, c["folds"], c["ids_train"])
    row = dict(item=item, score=s, Q=q, R=r, folds=pf, rho=float(spearmanr(pred, y)[0]), auc=auc(y > 1, pred))
    for v in VENUES:
        m = c["venue"] == v
        row[f"auc_{v}"] = auc(y[m] > 1, pred[m])
    return row


def best_of(res, items):
    return max((n for n, r in res.items() if r["item"] in items), key=lambda n: res[n]["score"])


def evaluate():
    c = load()
    res = json.loads(EVAL_F.read_text()) if EVAL_F.exists() else {}
    for rnd in (0, 1):  # round 1 adds the item-4 row that depends on the best item-3 row
        best3 = best_of(res, [3])[len("v2 + "):] if rnd else None
        for n, (item, pred) in variants(c, best3).items():
            if n in res:
                continue
            if time.time() - T0 > BUDGET:
                print(f"budget reached ({len(res)} rows done); rerun --eval to continue")
                return
            res[n] = evaluate_one(c, item, pred)
            EVAL_F.write_text(json.dumps(res, indent=1))
    print(f"eval complete: {len(res)} rows ({time.time() - T0:.0f}s this call)")


def report():
    res = json.loads(EVAL_F.read_text())
    print(f"{'variant':<34} {'score':>6} {'Q':>6} {'R':>6} {'rho':>6} {'auc':>6} "
          + " ".join(f"{v:>6}" for v in VENUES) + "  per-fold scores")
    for item in range(6):
        for n, r in res.items():
            if r["item"] == item:
                print(f"{n:<34} {r['score']:6.4f} {r['Q']:6.4f} {r['R']:6.4f} {r['rho']:6.4f} {r['auc']:6.4f} "
                      + " ".join(f"{r['auc_' + v]:6.4f}" for v in VENUES) + "  "
                      + " ".join(f"{x:.4f}" for x in r["folds"]))
    print(f"best of items 2-5: {best_of(res, [2, 3, 4, 5])}   best of items 2-3: {best_of(res, [2, 3])}")
    if BOOT_F.exists():
        boot_summary(res)


# ---------------------------------------------------------------- paired bootstrap
def boot_names(res):
    return ["v2", best_of(res, [2, 3, 4, 5]), best_of(res, [2, 3])]


def boot():
    """Same resampling as experiments/eval_rank.py noise(): rows resampled with replacement within each
    fold, generator seeded with (SEED, i); every blend gets the full cross-fit protocol."""
    c = load()
    res = json.loads(EVAL_F.read_text())
    names = boot_names(res)
    V = variants(c, best_of(res, [3])[len("v2 + "):])
    preds = [V[n][1] for n in names]
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    n_boot = _arg("--n-boot", 100)
    rows = np.load(BOOT_F).tolist() if BOOT_F.exists() else []
    # eval_rank.py --noise already scored v2 on exactly these resamples (column 0); the first 10
    # were recomputed here and matched to 0.0, so the cached values are reused to halve the runtime.
    ref = OOF / "tmp_noise_boot.npy"
    v2_ref = np.load(ref)[:, 0] if ref.exists() else None
    while len(rows) < n_boot and time.time() - T0 < BUDGET:
        rng = np.random.default_rng([SEED, len(rows)])
        idx = np.concatenate([rng.choice(np.where(folds == k)[0], int((folds == k).sum()), replace=True)
                              for k in np.unique(folds)])
        idx.sort()
        done = {}  # identical variants (best overall == best of 2-3) are scored once
        if v2_ref is not None and len(rows) < len(v2_ref):
            done["v2"] = float(v2_ref[len(rows)])
        rows.append([done.setdefault(n, E.crossfit_score(p[idx], y[idx], folds[idx], ids[idx])[0])
                     for n, p in zip(names, preds)])
        np.save(BOOT_F, np.array(rows))
    print(f"bootstrap: {len(rows)}/{n_boot} resamples done ({time.time() - T0:.0f}s this call)")
    boot_summary(res)


def boot_summary(res):
    r, names = np.load(BOOT_F), boot_names(res)
    if len(r) < 2:
        return
    ref = OOF / "tmp_noise_boot.npy"  # eval_rank.py --noise, column 0 = v2 on the same resamples
    if ref.exists():
        m = min(len(r), len(np.load(ref)))
        print(f"  v2 column vs eval_rank bootstrap: max|diff|={np.abs(r[:m, 0] - np.load(ref)[:m, 0]).max():.2e}")
    for j, n in enumerate(names):
        line = f"  {n:<30} mean={r[:, j].mean():.4f}  sd={r[:, j].std(ddof=1):.4f}"
        if j:
            d = r[:, j] - r[:, 0]
            line += (f"   paired diff vs v2: mean={d.mean():+.4f}  sd={d.std(ddof=1):.4f}  "
                     f"wins {(d > 0).mean():.1%} (ties {(d == 0).mean():.1%})  n={len(d)}")
        print(line)


if __name__ == "__main__":
    for flag, fn in (("--fit", fit), ("--eval", evaluate), ("--boot", boot), ("--report", report)):
        if flag in sys.argv:
            fn()
