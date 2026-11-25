"""Scratch helper (not repo code): v3d (+ member@1) scores, as gpu_tabicl.run_score but for ranking members.
Usage: python score_v3d.py MEMBER [MEMBER ...] [--boot N]   (run from /content/dm with DM_ARTIFACTS set)"""
import argparse, json, sys
from pathlib import Path
ROOT = Path("/content/dm")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from reading_priority import baseline as B
from reading_priority import crossfit as E
import v3c_harness as H

ap = argparse.ArgumentParser(); ap.add_argument("members", nargs="+"); ap.add_argument("--boot", type=int, default=100)
a = ap.parse_args()
c, v3c, _ = H.load_v3c()
y, folds, ids = c["y"], c["folds"], c["ids_train"]
paper = np.asarray(c["is_paper_train"]).astype(bool)
w3d = json.loads((E.ROOT / "_submited_container" / "rank-ft-3avg-bgel_ensemble" / "config.json").read_text(encoding="utf-8"))["weights"]
print("v3d weights:", w3d)
pool = dict(c["oof"])
for n in w3d:
    if n not in pool:
        pool[n] = E.calibrate_oof(np.load(E.OOF / f"{n}_oof.npy"), y, folds)
blend = lambda ww: B.combine({n: pool[n] for n in ww}, ww, {"is_paper": paper})
H.check_exact(v3c, y, folds, ids)
refs = {}
for name, pred in (("v3c", v3c), ("v3d", blend(w3d))):
    r = H.crossfit(pred, y, folds, ids)
    rb = H.boot(pred, y, folds, ids, a.boot) if a.boot else None
    refs[name] = (r, rb)
    print(f"{name} {r['score']:.4f} Q {r['Q']:.4f} R {r['R']:.4f} folds " + " ".join(f"{s:.4f}" for s in r["per_fold"]), flush=True)
for m in a.members:
    raw = np.load(E.OOF / f"{m}_oof.npy")
    assert raw.shape == y.shape and np.isfinite(raw).all()
    pool[m] = E.calibrate_oof(raw, y, folds)
    print(f"\n{m}: raw OOF Spearman {spearmanr(raw, y)[0]:.4f}, AUC(y>1) {roc_auc_score(y > 1, raw):.4f}; "
          f"corr(cal, v3c) {np.corrcoef(pool[m], v3c)[0, 1]:.3f}", flush=True)
    pred = blend(dict(w3d, **{m: w3d.get(m, 0.0) + 1.0}))
    r = H.crossfit(pred, y, folds, ids)
    bp = H.boot(pred, y, folds, ids, a.boot) if a.boot else None
    for refname in ("v3d", "v3c"):
        ref, rb = refs[refname]
        line = (f"  v3d+{m}@1 {r['score']:.4f} ({r['score'] - ref['score']:+.4f} vs {refname}) Q {r['Q']:.4f} R {r['R']:.4f} "
                f"fold d " + " ".join(f"{u - v:+.4f}" for u, v in zip(r["per_fold"], ref["per_fold"])))
        if a.boot:
            s = H.paired(bp - rb)
            line += f" | boot {s['mean']:+.4f} +- {s['sd']:.4f} wins {s['win']:.0%}"
        print(line, flush=True)
print("SCORE_V3D_DONE")
