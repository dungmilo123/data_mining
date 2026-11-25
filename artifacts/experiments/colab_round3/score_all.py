"""Scratch helper (not repo code): the eval_variants.py --ref v3c configurations (--add M:1, --combo v3c3+M) and
v3d + M@1, scored with the exact fast harness experiments/v3c_harness.py (crossfit == crossfit.crossfit_score,
asserted; bootstrap resamples identical to eval_variants.py, the v3c reference checked against its cache).
Usage (from /content/dm, DM_ARTIFACTS set): python score_all.py MEMBER [...] [--boot N]"""
import argparse, json, sys
from pathlib import Path
ROOT = Path("/content/dm")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from reading_priority import crossfit as E
import v3c_harness as H

ap = argparse.ArgumentParser(); ap.add_argument("members", nargs="+"); ap.add_argument("--boot", type=int, default=100)
a = ap.parse_args()
c, v3c, _ = H.load_v3c()
y, folds, ids = c["y"], c["folds"], c["ids_train"]
w3c = json.loads((H.CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
w3d = json.loads((E.ROOT / "_submited_container" / "rank-ft-3avg-bgel_ensemble" / "config.json").read_text(encoding="utf-8"))["weights"]
three = ["ft_rank", "ft_rank_s100", "ft_rank_bges"]
assert all(abs(w3c[n] - 2.5 / 3) < 1e-12 for n in three), w3c
v1 = {n: w for n, w in w3c.items() if n not in three}
print("v1 weights", v1)
def load(n):
    if n not in c["oof"]:
        raw = np.load(E.OOF / f"{n}_oof.npy"); assert raw.shape == y.shape and np.isfinite(raw).all(), n
        c["oof"][n] = E.calibrate_oof(raw, y, folds)
for n in w3d: load(n)
s0, d0 = H.check_exact(v3c, y, folds, ids); print(f"harness check v3c {s0:.4f} (max diff {d0:.1e})")
v3d = E.blend(c, w3d)
refs = {}
for name, pred in (("v3c", v3c), ("v3d", v3d)):
    r = H.crossfit(pred, y, folds, ids)
    if name == "v3c":
        rb, chk = H.v3c_boot_reference(pred, y, folds, ids, a.boot); print(f"v3c bootstrap vs eval_variants cache: max diff {chk}")
    else:
        rb = H.boot(pred, y, folds, ids, a.boot)
    refs[name] = (r, rb)
    print(f"{name} {r['score']:.4f} Q {r['Q']:.4f} R {r['R']:.4f} folds " + " ".join(f"{s:.4f}" for s in r["per_fold"])
          + f" | boot mean {rb.mean():.4f} sd {rb.std(ddof=1):.4f}", flush=True)
def report(label, w, refnames):
    pred = E.blend(c, w)
    r = H.crossfit(pred, y, folds, ids); bp = H.boot(pred, y, folds, ids, a.boot)
    print(f"  {label}: Spearman {spearmanr(pred, y)[0]:.4f} AUC {roc_auc_score(y > 1, pred):.4f}", flush=True)
    for rn in refnames:
        ref, rb = refs[rn]; s = H.paired(bp - rb)
        print(f"    {r['score']:.4f} ({r['score'] - ref['score']:+.4f} vs {rn}) Q {r['Q']:.4f} R {r['R']:.4f} fold d "
              + " ".join(f"{u - v:+.4f}" for u, v in zip(r["per_fold"], ref["per_fold"]))
              + f" | boot {s['mean']:+.4f} +- {s['sd']:.4f} wins {s['win']:.0%} (ties {s['ties']:.0%})", flush=True)
for m in a.members:
    raw = np.load(E.OOF / f"{m}_oof.npy"); load(m)
    zs = np.empty_like(raw)
    for k in np.unique(folds):
        i = folds == k; zs[i] = (raw[i] - raw[i].mean()) / raw[i].std()
    print(f"\n{m}: raw OOF Spearman {spearmanr(raw, y)[0]:.4f} (z per fold {spearmanr(zs, y)[0]:.4f}), AUC(y>1) {roc_auc_score(y > 1, raw):.4f}; "
          f"corr(cal, v3c) {np.corrcoef(c['oof'][m], v3c)[0, 1]:.3f}", flush=True)
    report(f"(a) v3c+{m}@1", dict(w3c, **{m: 1.0}), ["v3c"])
    report(f"(b) v3d+{m}@1", dict(w3d, **{m: 1.0}), ["v3d", "v3c"])
    wc = dict(v1, **{n: 2.5 / 4 for n in three + [m]})
    report(f"(c) combo {'+'.join(three + [m])}", wc, ["v3c"])
print("SCORE_ALL_DONE")
