"""Semi-supervised label spreading and a gte-large SVR as extra members on v3c (no LLM; seed-0 cross-fit).

Members (each predicts on the 1-5 label scale; hyperparameters fixed before scoring):
  lspread_bgel    sklearn LabelSpreading (kNN graph, n_neighbors 10, alpha 0.8) over ALL 3,090 titles
                  (train + test, bge-large-en-v1.5 title embeddings). Transductive: test titles are unlabelled
                  nodes (no test labels exist or are used). For OOF fold k the labels of fold k are hidden as well,
                  so each fold's prediction uses only the other folds' labels; the test prediction uses all train
                  labels. Output = expected rating from the spread class distribution.
  lspread_minilm  same on all-MiniLM-L6-v2 title embeddings.
  svr_gte         SVR(C 1, epsilon 0.3) on gte-large title embeddings (cached, not in the baseline's
                  EMB_MODELS), same settings as the baseline SVR.

Reports, as experiments/exp_rules_clusters.py: members alone (Spearman, AUC y>1, partial Spearman given the v3c
OOF blend), v3c + member at --weights (v3c total weight 5, exact v3c harness), paired bootstrap of the top --top
members by partial Spearman. Saves artifacts/oof/ssl_<name>_{oof,test}.npy unless --no-save.

Usage:  DM_THREADS=2 uv run --frozen python experiments/exp_semisup.py [--boot 100] [--top 2] [--no-save]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

THREADS = os.environ.get("DM_THREADS", "2")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = THREADS

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.semi_supervised import LabelSpreading  # noqa: E402
from sklearn.svm import SVR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from reading_priority import crossfit as E  # noqa: E402
from reading_priority.data import ARTIFACTS  # noqa: E402
import v3c_harness as H  # noqa: E402
from exp_emb import partial_spearman  # noqa: E402

N_NEIGHBORS, ALPHA = 10, 0.8
EMBS = {"bgel": "bge-large-en-v1.5", "minilm": "all-MiniLM-L6-v2", "gte": "gte-large"}


def load_emb(short, n_rows):
    e = np.load(Path(ARTIFACTS) / f"emb_{EMBS[short]}_title.npy").astype(np.float64)
    assert e.shape[0] == n_rows, (short, e.shape)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def spread(Z, y_lab):
    """LabelSpreading over all rows; y_lab = rating for labelled rows, -1 for unlabelled. Expected rating."""
    m = LabelSpreading(kernel="knn", n_neighbors=N_NEIGHBORS, alpha=ALPHA, max_iter=1000).fit(Z, y_lab)
    P = m.label_distributions_
    return P @ m.classes_.astype(float)


def lspread_member(Z, y, folds):
    n_tr = len(y)
    oof = np.empty(n_tr)
    for k in np.unique(folds):
        lab = np.full(len(Z), -1)
        tr = folds != k
        lab[:n_tr][tr] = y[tr]
        oof[folds == k] = spread(Z, lab)[:n_tr][folds == k]
    lab = np.full(len(Z), -1)
    lab[:n_tr] = y
    return oof, spread(Z, lab)[n_tr:]


def svr_member(Z, y, folds):
    n_tr = len(y)
    oof = np.empty(n_tr)
    for k in np.unique(folds):
        tr = folds != k
        oof[folds == k] = SVR(C=1.0, epsilon=0.3).fit(Z[:n_tr][tr], y[tr]).predict(Z[:n_tr][folds == k])
    return oof, SVR(C=1.0, epsilon=0.3).fit(Z[:n_tr], y).predict(Z[n_tr:])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    c, v3c, _ = H.load_v3c()
    y, folds, idtr = c["y"], c["folds"], c["ids_train"]
    n_tr = len(y)
    n_rows = n_tr + len(c["ids_test"])
    y = np.asarray(y).astype(int)

    print("members alone (OOF, seed-0 folds); partial = partial Spearman given the v3c OOF blend "
          f"(95% noise band about +-{1.96 / np.sqrt(n_tr):.3f}):")
    print(f"  {'v3c blend':<16} sp={spearmanr(v3c, y)[0]:.4f} auc={roc_auc_score(y > 1, v3c):.4f}")
    mem = {"lspread_bgel": lspread_member(load_emb("bgel", n_rows), y, folds),
           "lspread_minilm": lspread_member(load_emb("minilm", n_rows), y, folds),
           "svr_gte": svr_member(load_emb("gte", n_rows), y, folds)}
    members = {}
    for n, (oof, te) in mem.items():
        assert np.isfinite(oof).all() and np.isfinite(te).all(), n
        ps = partial_spearman(oof, y, v3c)
        print(f"  {n:<16} sp={spearmanr(oof, y)[0]:.4f} auc={roc_auc_score(y > 1, oof):.4f} partial={ps:+.4f} "
              f"(test mean {te.mean():.2f}, sd {te.std():.2f})", flush=True)
        members[n] = (oof, ps)
        if not args.no_save:
            np.save(E.OOF / f"ssl_{n}_oof.npy", oof)
            np.save(E.OOF / f"ssl_{n}_test.npy", te)

    base, diff = H.check_exact(v3c, y, folds, idtr)
    rb = H.crossfit(v3c, y, folds, idtr)
    print(f"\nv3c + member at weight W (v3c total weight 5); harness == crossfit_score (max diff {diff:.1e}):")
    print(f"  {'v3c':<20} score={rb['score']:.4f} Q={rb['Q']:.4f} R={rb['R']:.4f} folds "
          + " ".join(f"{v:.4f}" for v in rb["per_fold"]))
    w = json.loads((H.CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
    preds = {}
    for n, (oof, _) in members.items():
        for wt in args.weights:
            p = E.B.combine(dict(c["oof"], **{n: oof}), dict(w, **{n: wt}), {"is_paper": c["is_paper_train"]})
            r = H.crossfit(p, y, folds, idtr)
            preds[f"{n}@{wt:g}"] = p
            print(f"  +{n + '@' + format(wt, 'g'):<19} score={r['score']:.4f} Q={r['Q']:.4f} R={r['R']:.4f} "
                  f"d={r['score'] - rb['score']:+.4f} fold d "
                  + " ".join(f"{a - b:+.4f}" for a, b in zip(r["per_fold"], rb["per_fold"])), flush=True)

    if args.boot > 0:
        top = sorted(members, key=lambda n: -members[n][1])[:args.top]
        keys = [f"{n}@{wt:g}" for n in top for wt in args.weights]
        print(f"\npaired bootstrap within folds, {args.boot} resamples (cutoff re-tuned), top {args.top} by partial "
              f"Spearman; p = share diff<=0, Bonferroni x{len(keys)}:", flush=True)
        ref, chk = H.v3c_boot_reference(v3c, y, folds, idtr, args.boot)
        print(f"  v3c mean={ref.mean():.4f} (eval_variants cache check: {chk})")
        for k in keys:
            d = H.boot(preds[k], y, folds, idtr, args.boot) - ref
            s = H.paired(d)
            print(f"  +{k:<20} diff {s['mean']:+.4f} +- {s['sd']:.4f}  wins {s['win']:.0%}  "
                  f"p_bonf {min(1.0, (d <= 0).mean() * len(keys)):.2f}", flush=True)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
