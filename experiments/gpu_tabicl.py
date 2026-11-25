"""TabICL member: tabular in-context-learning foundation model on PCA-reduced title embeddings (GPU experiment).

TabICL (pip package `tabicl`, BSD-3; checkpoint downloaded from Hugging Face on first use) is a pretrained
transformer that predicts a table's labels in context, without gradient training on our rows. Not an LLM.

Features (fit only on the training rows of each fold, then applied to the held-out fold / test):
    per embedding block of reading_priority.embed.EMB_MODELS (six cached title embeddings):
    PCA to --pca components (default 16 -> 96 dims), concatenated, plus venue one-hot and year (numeric).
Target: --target binary (default): y > 1, output P(y > 1);  --target ordinal: 5-class, output sum_k k * p_k.
Folds: the seed-0 cross-fit folds (crossfit.make_folds, checked against <ARTIFACTS>/oof/folds.npy if present).
Outputs in <DM_ARTIFACTS or artifacts>/oof/:
    tabicl_<tag>_oof.npy   (2494, train order)   fold k model fit on the other folds
    tabicl_<tag>_test.npy  (596, test order)     model and PCA fit on all train rows
    tabicl_<tag>_meta.json settings, tabicl version, constructor kwargs used, seconds
Existing outputs are not overwritten without --force. TabICL random_state = SEED + k for fold k, SEED for the test
fit (GPU AMP inference is not bit-deterministic). The six cached embeddings must exist (no silent re-embedding).

--score (CPU, no TabICL needed): calibrates the OOF member like the ranking members (crossfit.calibrate_oof)
and reports Spearman / AUC(y>1), the member alone, v3c + member at 0.5 / 1.0 and v3d (v3c + ft_rank_bgel_f12
at weight 1, weights from the v3d container's config.json, read-only) + member at 0.5 / 1.0, each with fold
deltas and a paired bootstrap vs the matching reference (seed-0 cross-fit, v3c_harness).

Usage (Colab GPU, repo copy with datasets/ and artifacts/emb_<model>_title.npy for the six EMB_MODELS):
    pip install tabicl
    python experiments/gpu_tabicl.py                       # binary, tag bin16
    python experiments/gpu_tabicl.py --target ordinal --tag ord16
Score (CPU, needs the artifacts/oof cache of v3c / v3d):
    DM_THREADS=2 uv run --frozen python experiments/gpu_tabicl.py --score --tag bin16 [--boot 100]
"""
import argparse
import gc
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

THREADS = os.environ.get("DM_THREADS", "2")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = THREADS

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from reading_priority import baseline as B  # noqa: E402
from reading_priority import crossfit as E  # noqa: E402
from reading_priority import embed as EMB  # noqa: E402
from reading_priority.embed import EMB_MODELS  # noqa: E402

SEED = B.SEED
V3D_CONTAINER = E.ROOT / "_submited_container" / "rank-ft-3avg-bgel_ensemble"
V3D_EXTRA = "ft_rank_bgel_f12"


def ids_sha1(ids):
    return hashlib.sha1("\n".join(np.asarray(ids).astype(str)).encode("utf-8")).hexdigest()


def out_paths(tag):
    stem = E.OOF / f"tabicl_{tag}"
    return Path(f"{stem}_oof.npy"), Path(f"{stem}_test.npy"), Path(f"{stem}_meta.json")


# ----------------------------------------------------------------------------------------------- features
def features(blocks, venue, year, fit_rows, apply_rows, n_pca):
    """X for fit_rows and for each array in apply_rows (row-space indices). PCA, venue levels and the year
    fill value come from fit_rows only."""
    venues = sorted(set(venue[fit_rows]))
    y_fill = float(np.nanmedian(year[fit_rows]))

    def meta(rows):
        oh = (venue[rows][:, None] == np.array(venues)[None, :]).astype(np.float64)
        yr = np.where(np.isnan(year[rows]), y_fill, year[rows])[:, None]
        return [oh, yr]

    pcs = [PCA(n_components=n_pca, svd_solver="full", random_state=SEED).fit(X[fit_rows]) for X in blocks]
    make = lambda rows: np.hstack([p.transform(X[rows]) for p, X in zip(pcs, blocks)] + meta(rows))  # noqa: E731
    return make(fit_rows), [make(r) for r in apply_rows]


# ----------------------------------------------------------------------------------------------- TabICL
def make_classifier(opts, seed):
    """opts: n_estimators, device, batch_size, use_amp (None = TabICL default, not passed)."""
    from tabicl import TabICLClassifier  # lazy: only needed for the fit (Colab)

    params = inspect.signature(TabICLClassifier.__init__).parameters
    want = dict(opts, random_state=seed)
    kw = {k: v for k, v in want.items() if v is not None and k in params}
    skipped = sorted(k for k, v in want.items() if v is not None and k not in params)
    if skipped:
        print(f"TabICLClassifier does not accept {skipped}; not passed", flush=True)
    return TabICLClassifier(**kw), kw


def free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def fit_predict(Xa, ya, Xbs, target, opts, seed):
    """Predictions for each X in Xbs, the constructor kwargs used and the checkpoint version (if exposed)."""
    clf, kw = make_classifier(opts, seed)
    clf.fit(Xa, ya)
    classes = np.asarray(clf.classes_)
    outs = []
    for Xb in Xbs:
        p = np.asarray(clf.predict_proba(Xb), dtype=np.float64)
        outs.append(p[:, list(classes).index(1)] if target == "binary" else p @ classes.astype(np.float64))
    ckpt = getattr(clf, "checkpoint_version", None)
    del clf
    free_gpu()
    return outs, kw, (None if ckpt is None else str(ckpt))


def seed_everything():
    np.random.seed(SEED)
    try:
        import torch
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def run_fit(args):
    f_oof, f_test, f_meta = out_paths(args.tag)
    if not args.force and (f_oof.exists() or f_test.exists()):
        sys.exit(f"{f_oof.name} / {f_test.name} exist in {E.OOF}; use --force or another --tag")
    seed_everything()
    from importlib.metadata import version
    tabicl_version = version("tabicl")

    missing = [str(EMB.path(m, "title")) for m in EMB_MODELS if not EMB.path(m, "title").exists()]
    assert not missing, f"missing cached title embeddings (would re-embed): {missing}"
    tr, te, emb = B.load()
    y = tr["Label"].to_numpy()
    folds = E.fold_index(E.make_folds(tr, y), len(tr))
    if (E.OOF / "folds.npy").exists():
        assert (np.load(E.OOF / "folds.npy") == folds).all(), "folds differ from the cached folds.npy"
        assert (np.load(E.OOF / "ids_train.npy") == tr["id"].to_numpy().astype(str)).all()
    # shared row space (data.load_frames): train rows 0..n_tr-1 in train order, then test rows in test order
    rows_tr, rows_te = tr["row"].to_numpy(), te["row"].to_numpy()
    assert (rows_tr == np.arange(len(tr))).all() and (rows_te == len(tr) + np.arange(len(te))).all()
    blocks = [np.asarray(emb[m], dtype=np.float64) for m in EMB_MODELS]
    assert all(len(X) == len(tr) + len(te) for X in blocks)
    venue = pd.concat([tr["venue"], te["venue"]]).fillna("NA").astype(str).to_numpy()
    year = pd.to_numeric(pd.concat([tr["year"], te["year"]]), errors="coerce").to_numpy(np.float64)
    target = (y > 1).astype(int) if args.target == "binary" else y.astype(int)
    opts = dict(n_estimators=args.n_estimators, device=args.device, batch_size=args.batch_size, use_amp=args.use_amp)

    t0 = time.time()
    oof = np.full(len(tr), np.nan)
    for k in np.unique(folds):
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        Xa, (Xb,) = features(blocks, venue, year, rows_tr[a], [rows_tr[b]], args.pca)
        (oof[b],), kw, ckpt = fit_predict(Xa, target[a], [Xb], args.target, opts, SEED + int(k))
        print(f"fold {k}: {Xa.shape[1]} features, Spearman {spearmanr(oof[b], y[b])[0]:.4f}, "
              f"{time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(oof).all()
    Xa, (Xt,) = features(blocks, venue, year, rows_tr, [rows_te], args.pca)
    (test,), kw, ckpt = fit_predict(Xa, target, [Xt], args.target, opts, SEED)
    assert np.isfinite(test).all() and len(test) == len(te)
    secs = time.time() - t0
    print(f"OOF Spearman {spearmanr(oof, y)[0]:.4f}, AUC(y>1) {roc_auc_score(y > 1, oof):.4f}; {secs:.0f}s")

    E.OOF.mkdir(parents=True, exist_ok=True)
    np.save(f_oof, np.asarray(oof, dtype=np.float64))
    np.save(f_test, np.asarray(test, dtype=np.float64))
    meta = dict(member=f"tabicl_{args.tag}", pca=args.pca, n_features=int(Xa.shape[1]), target=args.target,
                seed=SEED, seed_rule="random_state = seed + k for fold k, seed for the test fit",
                deterministic_note="GPU (AMP) inference is not bit-deterministic", ids_train_sha1=ids_sha1(tr["id"]),
                n_train=len(tr), n_test=len(te), tabicl_version=tabicl_version, checkpoint_version=ckpt, classifier_kwargs=kw, blocks=list(EMB_MODELS),
                meta_features=["venue one-hot", "year"], seconds=round(secs, 1))
    f_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {f_oof}, {f_test}, {f_meta}")


# ----------------------------------------------------------------------------------------------- scoring
def run_score(args):
    import v3c_harness as H

    f_oof, _, f_meta = out_paths(args.tag)
    assert f_meta.exists(), f"missing {f_meta}"
    meta = json.loads(f_meta.read_text(encoding="utf-8"))
    assert "n_features" in meta and "target" in meta and "ids_train_sha1" in meta, f"incomplete {f_meta}"
    raw = np.load(f_oof)
    c, v3c, _ = H.load_v3c()
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    paper = np.asarray(c["is_paper_train"]).astype(bool)
    assert len(raw) == len(y) == len(ids), "OOF length differs from the train ids"
    assert np.isfinite(raw).all() and raw.std() > 0, "OOF member is not finite or constant"
    assert meta["ids_train_sha1"] == ids_sha1(ids), "tabicl meta was fit on different train ids"
    print(f"tabicl_{args.tag}: target {meta['target']}, {meta['n_features']} features, pca {meta.get('pca')}")
    w3c = json.loads((H.CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
    f_v3d = E.OOF / f"{V3D_EXTRA}_oof.npy"
    has_v3d = f_v3d.exists()
    if has_v3d:
        w3d = json.loads((V3D_CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
        c["oof"][V3D_EXTRA] = E.calibrate_oof(np.load(f_v3d), y, folds)
    else:
        print(f"note: {f_v3d} missing; v3d section skipped")
    tag = f"tabicl_{args.tag}"
    cal = E.calibrate_oof(raw, y, folds)
    pool = dict(c["oof"], **{tag: cal})
    blend = lambda ww: B.combine({n: pool[n] for n in ww}, ww, {"is_paper": paper})  # noqa: E731
    refs_in = [("v3c", v3c)] + ([("v3d", blend(w3d))] if has_v3d else [])

    refs = {}
    for name, pred in refs_in:
        r = H.crossfit(pred, y, folds, ids)
        rb = None
        if args.boot:
            rb = (H.v3c_boot_reference(pred, y, folds, ids, args.boot)[0] if name == "v3c"
                  else H.boot(pred, y, folds, ids, args.boot))
        refs[name] = (r, rb)
        print(f"{name} {r['score']:.4f} Q {r['Q']:.4f} R {r['R']:.4f} folds "
              + " ".join(f"{s:.4f}" for s in r["per_fold"]), flush=True)

    def report(name, pred, refname):
        ref, rb = refs[refname]
        r = H.crossfit(pred, y, folds, ids)
        line = (f"{name:<26} {r['score']:.4f} ({r['score'] - ref['score']:+.4f} vs {refname}) Q {r['Q']:.4f} "
                f"R {r['R']:.4f} fold d " + " ".join(f"{a - b:+.4f}" for a, b in zip(r["per_fold"], ref["per_fold"])))
        if args.boot:
            s = H.paired(H.boot(pred, y, folds, ids, args.boot) - rb)
            line += f" | boot {s['mean']:+.4f} +- {s['sd']:.4f} wins {s['win']:.0%}"
        print(line, flush=True)

    print(f"{tag}: Spearman {spearmanr(raw, y)[0]:.4f}, AUC(y>1) {roc_auc_score(y > 1, raw):.4f} "
          f"(svr {spearmanr(c['oof']['svr'], y)[0]:.4f} / {roc_auc_score(y > 1, c['oof']['svr']):.4f}); "
          f"corr with svr {np.corrcoef(raw, c['oof']['svr'])[0, 1]:.3f}, with v3c {np.corrcoef(cal, v3c)[0, 1]:.3f}")
    report(f"{tag} alone", B.combine({tag: cal}, {tag: 1.0}, {"is_paper": paper}), "v3c")
    for refname, w in [("v3c", w3c)] + ([("v3d", w3d)] if has_v3d else []):
        for wt in (0.5, 1.0):
            report(f"{refname} + {tag}@{wt}", blend(dict(w, **{tag: wt})), refname)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="bin16", help="output name tabicl_<tag>_* (default bin16)")
    ap.add_argument("--pca", type=int, default=16, help="PCA components per embedding block (default 16)")
    ap.add_argument("--target", choices=("binary", "ordinal"), default="binary")
    ap.add_argument("--n-estimators", type=int, default=None,
                    help="TabICLClassifier n_estimators (passed only if the constructor accepts it)")
    ap.add_argument("--device", default=None, help="TabICLClassifier device, e.g. cuda (default: its own choice)")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="TabICLClassifier batch_size (its default 8; passed only if accepted)")
    ap.add_argument("--use-amp", action=argparse.BooleanOptionalAction, default=None,
                    help="TabICLClassifier use_amp (default: its own; passed only if accepted)")
    ap.add_argument("--force", action="store_true", help="overwrite existing tabicl_<tag>_* outputs")
    ap.add_argument("--score", action="store_true", help="score the cached OOF member (CPU, no TabICL)")
    ap.add_argument("--boot", type=int, default=100, help="bootstrap resamples for --score (0 = off)")
    args = ap.parse_args()
    run_score(args) if args.score else run_fit(args)


if __name__ == "__main__":
    main()
