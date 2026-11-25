"""Label-free neighbour-title context members (no LLM, no new dependency; numpy / sklearn only).

Paper ids are ordered venue -> year (descending) -> table of contents, so papers next to each other in id order
often belong to the same session or track. A vague title may become clearer from its neighbours' titles. Unlike
the ID-neighbour label feature and the lag-1 residual correction (both used neighbours' LABELS, no gain), this
uses only the neighbours' TITLE EMBEDDINGS, over the combined train + test pool (test titles are unlabeled inputs,
as in exp_semisup.py). No label of any neighbour is used.

Context: rows are grouped by (venue, year) and sorted by the numeric id inside each group. For every encoder
block of EMB_MODELS (L2-normalised title embeddings), ctx_k = mean of the embeddings of the +-k neighbours in the
group (the row itself excluded), renormalised; a row with no neighbour (group of size 1) gets a zero vector.

Members (raw OOF on the seed-0 cross-fit folds of v3c_harness; test fit on all train rows), all fixed up front:
  nb_ridge_k1    Ridge(alpha 8, as the baseline ridge) on [own embeddings || 0.5 * ctx_1] over all six blocks
  nb_ridge_k2    same with ctx_2
  nb_ctxonly_k2  Ridge(alpha 8) on ctx_2 alone (diagnostic: the signal in the neighbours' titles)
Raw predictions are written to <ARTIFACTS>/oof/<member>_{oof,test}.npy (+ <member>_meta.json with the settings),
so a candidate CSV can be built later (calibrate with crossfit.calibrate_oof / calibrate_test).

Report (style of exp_kernels.py): Spearman, partial Spearman with y given the v3c OOF blend (rank residuals, as in
exp_s2.py / exp_emb.py), then each member calibrated (crossfit.calibrate_oof) alone, v3c + member at 0.5 / 1.0 and
v3d (v3c + ft_rank_bgel_f12 at 1, weights from the v3d container's config.json, read-only) + member at 0.5 / 1.0,
with fold deltas and a paired bootstrap (--boot resamples, cutoff re-tuned). The v3d section is skipped if
<ARTIFACTS>/oof/ft_rank_bgel_f12_oof.npy is missing.

Needs: <ARTIFACTS>/emb_<model>_title.npy for the six EMB_MODELS and the artifacts/oof cache of v3c (+ v3d).
RAM: ~1.5-2 GB (dense 2,494 x 9,472 float64 design); run on Colab CPU, not on the 8 GB local machine.

Usage:  DM_THREADS=2 uv run --frozen python experiments/exp_neighbour_titles.py --boot 100
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

THREADS = os.environ.get("DM_THREADS", "2")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = THREADS

import numpy as np  # noqa: E402
from scipy.stats import pearsonr, rankdata, spearmanr  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from reading_priority import baseline as B  # noqa: E402
from reading_priority.embed import EMB_MODELS  # noqa: E402
import v3c_harness as H  # noqa: E402

E = H.E
ALPHA = 8.0  # baseline.Ensemble ridge
CTX_W = 0.5  # weight of the context block next to the own embeddings
V3D_CONTAINER = E.ROOT / "_submited_container" / "rank-ft-3avg-bgel_ensemble"
V3D_EXTRA = "ft_rank_bgel_f12"
# member -> (k, use own embeddings)
MEMBERS = {"nb_ridge_k1": (1, True), "nb_ridge_k2": (2, True), "nb_ctxonly_k2": (2, False)}


def l2n(X):
    X = np.asarray(X, np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def ids_sha1(ids):
    return hashlib.sha1("\n".join(np.asarray(ids).astype(str)).encode("utf-8")).hexdigest()


def id_groups(venue, year, ids):
    """Row indices per (venue, year) group, each sorted by the numeric id."""
    ids = np.asarray(ids).astype(np.int64)
    key = np.array([f"{v}\t{y}" for v, y in zip(venue, year)])
    out = []
    for g in sorted(set(key)):
        rows = np.where(key == g)[0]
        out.append(rows[np.argsort(ids[rows], kind="stable")])
    return out


def context(blocks, groups, k):
    """Per block: renormalised mean of the +-k id-order neighbours inside the group (self excluded); 0 if none."""
    out = [np.zeros_like(X) for X in blocks]
    for rows in groups:
        n = len(rows)
        for p in range(n):
            nb = rows[[q for q in range(max(0, p - k), min(n, p + k + 1)) if q != p]]
            if len(nb) == 0:
                continue
            for X, O in zip(blocks, out):
                v = X[nb].mean(0)
                O[rows[p]] = v / max(np.linalg.norm(v), 1e-12)
    return out


def ridge_oof_test(X, n_train, y, folds):
    """Ridge OOF on the train rows (first n_train rows of X) and a full-train fit for the test rows."""
    Xtr, Xte = X[:n_train], X[n_train:]
    oof = np.empty(n_train)
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        oof[b] = Ridge(alpha=ALPHA).fit(Xtr[a], y[a]).predict(Xtr[b])
    test = Ridge(alpha=ALPHA).fit(Xtr, y).predict(Xte)
    return oof, test


def partial_spearman(s, y, z):
    rs, ry, rz = rankdata(s), rankdata(y), rankdata(z)
    res = lambda v: v - np.polyval(np.polyfit(rz, v, 1), rz)  # noqa: E731
    return pearsonr(res(rs), res(ry))[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boot", type=int, default=100, help="paired bootstrap resamples (0 = off)")
    args = ap.parse_args()

    c, v3c, _ = H.load_v3c()
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    paper = np.asarray(c["is_paper_train"]).astype(bool)
    tr, te, emb = B.load()
    assert (tr["id"].astype(str).to_numpy() == np.asarray(ids).astype(str)).all(), "train ids differ from the cache"
    assert (te["id"].astype(str).to_numpy() == np.asarray(c["ids_test"]).astype(str)).all(), "test ids differ"
    n_tr = len(tr)
    rows = np.concatenate([tr["row"].to_numpy(), te["row"].to_numpy()])
    assert (rows == np.arange(n_tr + len(te))).all(), "row space is not train rows then test rows"

    # combined train + test pool, row space = train rows then test rows
    venue = np.concatenate([tr["venue"].astype(str).to_numpy(), te["venue"].astype(str).to_numpy()])
    year = np.concatenate([tr["year"].astype(int).to_numpy(), te["year"].astype(int).to_numpy()])
    all_ids = np.concatenate([tr["id"].astype(np.int64).to_numpy(), te["id"].astype(np.int64).to_numpy()])
    assert len(np.unique(all_ids)) == len(all_ids), "ids are not unique over train + test"
    groups = id_groups(venue, year, all_ids)
    sizes = np.array([len(g) for g in groups])
    print(f"{len(groups)} venue x year groups, size min {sizes.min()} median {np.median(sizes):.0f} max {sizes.max()}; "
          f"rows without a neighbour: {int((sizes == 1).sum())}", flush=True)

    blocks = [l2n(emb[m][rows]) for m in EMB_MODELS]
    ctx = {k: context(blocks, groups, k) for k in sorted({k for k, _ in MEMBERS.values()})}
    for k, cb in ctx.items():
        cos = np.mean([(X * C).sum(1).mean() for X, C in zip(blocks, cb)])
        print(f"ctx_{k}: mean cosine(own, ctx) over blocks {cos:.3f}", flush=True)

    w3c = json.loads((H.CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
    f_v3d = E.OOF / f"{V3D_EXTRA}_oof.npy"
    has_v3d = f_v3d.exists()
    if has_v3d:
        w3d = json.loads((V3D_CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
        c["oof"][V3D_EXTRA] = E.calibrate_oof(np.load(f_v3d), y, folds)
    else:
        print(f"note: {f_v3d} missing; v3d section skipped")

    # ---- fit members (raw OOF + test), save
    raws = {}
    for name, (k, own) in MEMBERS.items():
        parts = ([*blocks] if own else []) + [(CTX_W if own else 1.0) * C for C in ctx[k]]
        X = np.hstack(parts)
        oof, test = ridge_oof_test(X, n_tr, y, folds)
        del X
        assert np.isfinite(oof).all() and np.isfinite(test).all()
        np.save(E.OOF / f"{name}_oof.npy", oof)
        np.save(E.OOF / f"{name}_test.npy", test)
        meta = dict(member=name, k=k, own_embeddings=own, ctx_weight=CTX_W if own else 1.0, alpha=ALPHA,
                    models=list(EMB_MODELS), groups="venue x year, numeric id order, train + test pool, label-free",
                    folds="seed-0 cross-fit (artifacts/oof/folds.npy)", ids_train_sha1=ids_sha1(ids),
                    script="experiments/exp_neighbour_titles.py")
        (E.OOF / f"{name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        raws[name] = oof
        print(f"{name}: wrote {E.OOF / (name + '_{oof,test}.npy')}", flush=True)

    # ---- references
    pool = dict(c["oof"])
    blend = lambda ww: B.combine({n: pool[n] for n in ww}, ww, {"is_paper": paper})  # noqa: E731
    refs = {}
    for refname, pred in [("v3c", v3c)] + ([("v3d", blend(w3d))] if has_v3d else []):
        r = H.crossfit(pred, y, folds, ids)
        rb = None
        if args.boot:
            rb = (H.v3c_boot_reference(pred, y, folds, ids, args.boot)[0] if refname == "v3c"
                  else H.boot(pred, y, folds, ids, args.boot))
        refs[refname] = (r, rb)
        print(f"{refname} {r['score']:.4f} Q {r['Q']:.4f} R {r['R']:.4f} folds "
              + " ".join(f"{s:.4f}" for s in r["per_fold"]), flush=True)

    def report(name, pred, refname):
        ref, rb = refs[refname]
        r = H.crossfit(pred, y, folds, ids)
        line = (f"{name:<28} {r['score']:.4f} ({r['score'] - ref['score']:+.4f} vs {refname}) Q {r['Q']:.4f} "
                f"R {r['R']:.4f} fold d " + " ".join(f"{a - b:+.4f}" for a, b in zip(r["per_fold"], ref["per_fold"])))
        if args.boot:
            s = H.paired(H.boot(pred, y, folds, ids, args.boot) - rb)
            line += f" | boot {s['mean']:+.4f} +- {s['sd']:.4f} wins {s['win']:.0%}"
        print(line, flush=True)

    # ---- per member
    for name, raw in raws.items():
        cal = E.calibrate_oof(raw, y, folds)
        pool[name] = cal
        print(f"{name}: Spearman {spearmanr(raw, y)[0]:.4f}, AUC(y>1) {roc_auc_score(y > 1, raw):.4f}, "
              f"partial Spearman | v3c {partial_spearman(raw, y, v3c):+.4f} "
              f"(ridge {spearmanr(c['oof']['ridge'], y)[0]:.4f}, svr {spearmanr(c['oof']['svr'], y)[0]:.4f}); "
              f"corr with ridge {np.corrcoef(raw, c['oof']['ridge'])[0, 1]:.3f}, with v3c {np.corrcoef(cal, v3c)[0, 1]:.3f}",
              flush=True)
        report(f"{name} alone", B.combine({name: cal}, {name: 1.0}, {"is_paper": paper}), "v3c")
        for refname, w in [("v3c", w3c)] + ([("v3d", w3d)] if has_v3d else []):
            for wt in (0.5, 1.0):
                report(f"{refname} + {name}@{wt}", blend(dict(w, **{name: wt})), refname)


if __name__ == "__main__":
    main()
