"""Submission candidates scored on the non-iclp training rows only (the test set has no iclp; seed-0 cross-fit, OOF cache).

Columns: cross-fit on all rows; scored on non-iclp rows of each fold (cutoff tuned on all other-fold rows); and scored
on non-iclp rows with the cutoff tuned on non-iclp rows only (the closest match to test). No training.
Usage:  DM_THREADS=2 uv run --frozen python experiments/eval_noniclp.py
"""
import sys; from pathlib import Path; R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / 'experiments')); sys.path.insert(0, str(R / 'src'))
import numpy as np, pandas as pd, v3c_harness as H
from reading_priority import crossfit as E
c, v3c, _ = H.load_v3c()
y, f, ids = c["y"], c["folds"], c["ids_train"]
tr = pd.read_csv(R / 'datasets' / 'train.csv'); assert (tr.id.astype(str).values == ids).all()
non = (tr.venue != 'iclp').values
cal = lambda n: E.calibrate_oof(np.load(E.OOF/f"{n}_oof.npy"), y, f)
P = dict(c["oof"]); 
for n in ["ft_rank_bgel_f12","ft_rank_s200","ft_rank_s300","ft_rank_bges_s100"]: P[n]=cal(n)
P["ft"] = np.load(E.OOF/"ft_oof.npy")
base = {"ridge":1,"svr":.5,"knn":.5,"logit":.5}
cands = {"v1 (baseline)": base, "v2": dict(base, ft=2.5), "v3a": dict(base, ft_rank=2.5),
         "v3c": dict(base, ft_rank=2.5/3, ft_rank_s100=2.5/3, ft_rank_bges=2.5/3),
         "v3c+bgel_f12@1": dict(base, ft_rank=2.5/3, ft_rank_s100=2.5/3, ft_rank_bges=2.5/3, ft_rank_bgel_f12=1),
         "6-avg": dict(base, **{n:2.5/6 for n in ["ft_rank","ft_rank_s100","ft_rank_s200","ft_rank_s300","ft_rank_bges","ft_rank_bges_s100"]})}
print(f"{'config':<16} {'all rows':>8} {'non-iclp':>8} {'non-iclp tuned on non-iclp':>12}")
for k, w in cands.items():
    p = E.B.combine({n:P[n] for n in w}, w, {"is_paper": c["is_paper_train"]})
    a = H.crossfit(p, y, f, ids)["score"]; b = H.crossfit(p, y, f, ids, score_mask=non)["score"]
    r = H.crossfit(p, y, f, ids, score_mask=non, tune_mask=non)
    print(f"{k:<16} {a:8.4f} {b:8.4f} {r['score']:8.4f}  folds " + " ".join(f"{s:.4f}" for s in r["per_fold"]))
