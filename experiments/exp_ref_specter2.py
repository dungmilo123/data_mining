"""Members from the other team's repo (D:/Edu/Data_mining/ref_dm, public 0.67610) on our cross-fit folds.

ref_dm/model/pipeline.py is imported unchanged. Its branches are fitted on our seed-42 folds
(artifacts/oof/folds.npy) and on the full train for test, and cached as ranking-style components
(raw scores, calibrated later with crossfit.calibrate_oof / calibrate_test):
    ref_base   0.4 z_tfidf_ridge + 0.5 z_minilm_svr + 0.1 z_mpnet_svr   (their baseline)
    ref_spec2  SVR on the mean RBF kernel of the SPECTER2 proximity + regression adapter title
               embeddings, target (g + 0.5 I[g>0]) / 1.5                (their title_only:6)
    ref_full   0.5 ref_base + 0.5 ref_spec2                             (their final score)

Then every candidate is scored with the fast exact harness (experiments/v3c_harness.py) against
v3d (rank-ft-3avg-bgel_ensemble) and v3c, with the paired bootstrap of eval_variants.py.

Usage: uv run --frozen python experiments/exp_ref_specter2.py [--boot N]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3c_harness as H  # noqa: E402
from reading_priority import crossfit as E  # noqa: E402

REF = Path(os.environ.get("REF_DM", HERE.parents[1] / "ref_dm"))
NAMES = ("ref_base", "ref_spec2", "ref_full")


def compute():
    """Fit ref branches per fold and on the full train; write <name>_oof.npy / _test.npy."""
    sys.path.insert(0, str(REF))
    cwd = os.getcwd()
    os.chdir(REF)  # ref data.py uses relative paths
    try:
        from model import data as RD, pipeline as RP
        d = RD.load_data()
        grid = json.loads(Path("runs/specter2_title_focus_round19/design.json").read_text(encoding="utf-8"))["grid"]
    finally:
        os.chdir(cwd)
    s = grid[6]
    assert (s["C"], s["epsilon"], s["worthwhile_bonus"]) == (3, 0.01, 0.5), s
    ids_tr, y, folds = np.load(E.OOF / "ids_train.npy"), np.load(E.OOF / "y.npy"), np.load(E.OOF / "folds.npy")
    assert (d["train"]["id"].astype(str).values == ids_tr.astype(str)).all()
    assert (d["labels"][: len(y)] == y).all()
    n_tr, n_all = len(y), len(d["labels"])
    settings = {"spec": s}

    def run(a, b):
        p = RP.predict_components(d, a, b, settings)
        return {"ref_base": p["baseline"], "ref_spec2": p["spec"], "ref_full": 0.5 * p["baseline"] + 0.5 * p["spec"]}

    oof = {n: np.empty(n_tr) for n in NAMES}
    for k in range(E.N_FOLDS):
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        for n, v in run(a, b).items():
            oof[n][b] = v
    test = run(np.arange(n_tr), np.arange(n_tr, n_all))
    for n in NAMES:
        np.save(E.OOF / f"{n}_oof.npy", oof[n])
        np.save(E.OOF / f"{n}_test.npy", test[n])
        print(f"{n}: OOF written, Spearman-free check finite={np.isfinite(oof[n]).all()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=100)
    args = ap.parse_args()
    if not all((E.OOF / f"{n}_oof.npy").exists() for n in NAMES):
        compute()

    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    c, v3c, _ = H.load_v3c()
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    for n in ("ft_rank_bgel_f12",) + NAMES:
        c["oof"][n] = E.calibrate_oof(np.load(E.OOF / f"{n}_oof.npy"), y, folds)
    cfg = json.loads((E.ROOT / "_submited_container/rank-ft-3avg-bgel_ensemble/config.json").read_text())
    wd = cfg["weights"]
    v3d = E.blend(c, wd, "oof")
    H.check_exact(v3d, y, folds, ids)

    def rep(tag, pred):
        r = H.crossfit(pred, y, folds, ids)
        print(f"{tag:34s} S {r['score']:.4f} Q {r['Q']:.4f} R {r['R']:.4f} rho {spearmanr(pred, y)[0]:.4f} "
              f"AUC {roc_auc_score(y > 1, pred):.4f} folds {' '.join(f'{v:.4f}' for v in r['per_fold'])}")
        return r

    print("== alone (calibrated, no is_paper push-down)")
    for n in NAMES:
        rep(n, c["oof"][n])
    print("== references")
    rep("v3c", v3c)
    r_d = rep("v3d", v3d)
    cands = {}
    for n in NAMES:
        for w in (0.5, 1.0, 2.0, 3.0):
            cands[f"v3d + {n}@{w}"] = E.blend(c, {**wd, n: w}, "oof")
    print("== v3d + member")
    res = {t: rep(t, p) for t, p in cands.items()}
    if args.boot:
        b0 = H.boot(v3d, y, folds, ids, args.boot)
        print(f"== paired bootstrap vs v3d ({args.boot} resamples)")
        for t, p in cands.items():
            dd = H.boot(p, y, folds, ids, args.boot) - b0
            worse = sum(u < v for u, v in zip(res[t]["per_fold"], r_d["per_fold"]))
            print(f"{t:34s} {H.paired(dd)}  folds worse {worse}")


if __name__ == "__main__":
    main()
