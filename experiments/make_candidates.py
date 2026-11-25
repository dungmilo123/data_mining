"""Write two exploratory test submissions (not containers; for a public-LB check only) to artifacts/experiments/candidates/.

  A  v3c_bgelf12.csv   v3c + ft_rank_bgel_f12 (bge-large ranking fine-tune, first 12 layers frozen) at weight 1.
                       Cross-fit 0.6620 vs v3c 0.6604; >= v3c on fold seeds 42 / 1 / 2 (+0.0017 mean, corrected t 1.08).
                       Cutoff: baseline.best_cutoff on the full OOF blend (as the v3c container).
  B  v3c_noiclp.csv    v3c with the four baseline members (ridge, SVR, kNN, logit) refit without the iclp rows
                       (test has no iclp); fine-tunes unchanged. Non-iclp cross-fit 0.6371 vs 0.6345
                       (experiments/exp_drop_iclp.py). Cutoff: best_cutoff on the non-iclp OOF rows.
Both are within noise of v3c locally (below the +0.005 bar); the public LB (298 rows, SD ~0.02) cannot separate them
either. v3c stays the main submission unless a corrected local test says otherwise.

Usage:  DM_THREADS=2 uv run --frozen python experiments/make_candidates.py
"""
import os
import sys
from pathlib import Path

THREADS = os.environ.get("DM_THREADS", "2")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = THREADS

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "_submited_container" / "rank-ft-3avg_ensemble"))
from reading_priority import baseline as B  # noqa: E402
from reading_priority import crossfit  # noqa: E402
from reading_priority.data import OOF, load_test, write_submission  # noqa: E402
from rank_ft3 import blend as V3C  # noqa: E402  (read only)

OUT = ROOT / "artifacts" / "experiments" / "candidates"
BASE = ("ridge", "svr", "knn", "logit")
EXTRA = "ft_rank_bgel_f12"


def write(name, c, w, oof_pred, test_pred, cut_rows):
    cut = B.best_cutoff(c["ids_train"][cut_rows], oof_pred[cut_rows], c["y"][cut_rows], crossfit.SEED)
    test_ids = load_test(usecols=["id"])["id"]
    assert (test_ids.astype(str).to_numpy() == c["ids_test"]).all()
    sub = pd.DataFrame({"id": test_ids, "priority": B.to_priority(test_pred, cut).round(6)})
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.csv"
    write_submission(sub, path, distinct=True)
    n = int((sub["priority"] > 0).sum())
    print(f"{name}: cutoff {cut:.3f}, positives {n} ({n / len(sub):.1%}) -> {path.relative_to(ROOT)}")
    return sub


def main():
    cfg = V3C.load_config(ROOT / "_submited_container" / "rank-ft-3avg_ensemble")
    c = V3C.load_components(cfg)
    w = dict(cfg["weights"])
    ref = crossfit.blend(c, w, "test")
    all_rows = np.ones(len(c["y"]), bool)

    # A: + bgel_f12 at weight 1
    raw_oof, raw_te = np.load(OOF / f"{EXTRA}_oof.npy"), np.load(OOF / f"{EXTRA}_test.npy")
    c["oof"][EXTRA] = crossfit.calibrate_oof(raw_oof, c["y"], c["folds"])
    c["test"][EXTRA] = crossfit.calibrate_test(raw_oof, raw_te, c["y"], c["folds"])[0]
    wa = dict(w, **{EXTRA: 1.0})
    a = write("v3c_bgelf12", c, wa, crossfit.blend(c, wa, "oof"), crossfit.blend(c, wa, "test"), all_rows)

    # B: baseline members refit without iclp (OOF per fold + full-train fit for test)
    tr, te, emb = B.load()
    assert (tr["id"].astype(str).to_numpy() == c["ids_train"]).all()
    non = (tr["venue"] != "iclp").to_numpy()
    cb = {"oof": dict(c["oof"]), "test": dict(c["test"]), **{k: v for k, v in c.items() if k not in ("oof", "test")}}
    for n in BASE:
        cb["oof"][n] = np.empty(len(c["y"]))
    for k in range(crossfit.N_FOLDS):
        fit = np.where((c["folds"] != k) & non)[0]
        b = np.where(c["folds"] == k)[0]
        parts = B.Ensemble(emb).fit(tr.iloc[fit], c["y"][fit]).predict_parts(tr.iloc[b])
        for n in BASE:
            cb["oof"][n][b] = parts[n]
        print(f"  no-iclp fold {k} done", flush=True)
    parts = B.Ensemble(emb).fit(tr.iloc[np.where(non)[0]], c["y"][non]).predict_parts(te)
    for n in BASE:
        cb["test"][n] = parts[n]
    b_ = write("v3c_noiclp", cb, w, crossfit.blend(cb, w, "oof"), crossfit.blend(cb, w, "test"), non)

    v3c = pd.read_csv(ROOT / "_submited_container" / "rank-ft-3avg_ensemble" / "rank-ft-3avg_ensemble.csv")
    from scipy.stats import spearmanr
    for name, s in (("v3c_bgelf12", a), ("v3c_noiclp", b_)):
        both = ((s["priority"] > 0) & (v3c["priority"] > 0)).sum()
        print(f"{name} vs v3c: Spearman {spearmanr(s['priority'], v3c['priority'])[0]:.3f}, shared positives {both}, "
              f"only new {((s['priority'] > 0) & (v3c['priority'] == 0)).sum()}, "
              f"only v3c {((s['priority'] == 0) & (v3c['priority'] > 0)).sum()}")
    assert np.isfinite(ref).all()


if __name__ == "__main__":
    main()
