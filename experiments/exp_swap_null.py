"""swap-null (diagnostic, 2026-11-27): how large do cross-fit deltas get when nothing real changes?

Every cached OOF variant of v4a's two fine-tune slots (same backbone, recipe replicas or recipe tweaks that earlier rows
judged neutral: GPU replicas, TAPT, back-translation, distillation, venue batches, LambdaRank weights, recipe fixes ...)
is swapped into v4a (ordinal calibration and weights unchanged) and scored on the standard and test-mix views.
The spread of those deltas is an empirical null for "a member swap" on the seed-0 protocol; with N variants tried, the
expected best delta under that null is what a "winner" must clearly exceed.

Run from the worktree with DM_ROOT pointing at the working copy holding artifacts/:
  PYTHONPATH=$DM_ROOT/src uv run --project $DM_ROOT --frozen python experiments/exp_swap_null.py
Output: artifacts/experiments/swap-null/receipt.json
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(os.environ.get("DM_ROOT", ".")).resolve()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "_submited_container" / "ord-rkhs-2ft_ensemble"))
sys.path.insert(0, str(ROOT / "experiments"))
from ord_rkhs_2ft import blend as V  # noqa: E402
from reading_priority import crossfit as E  # noqa: E402
import exp_shift as XS  # noqa: E402

OUT = ROOT / "artifacts" / "experiments" / "swap-null"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
cfg = V.load_config(ROOT / "_submited_container" / "ord-rkhs-2ft_ensemble")
c = V.load_components(cfg, test=False)
y, folds, ids = c["y"], c["folds"], c["ids_train"]
paper = c["is_paper_train"].astype(bool)
ow = np.asarray(cfg["ordinal_utility_weights"])
tr, te = XS.frames()
w_mix, _ = XS.weights(tr, te)
base = E.blend(c, cfg["weights"], "oof")
b_s = E.crossfit_score(base, y, folds, ids)[0]
b_m = XS.crossfit(base, y, folds, ids, w_eval=w_mix)["score"]
b_auc = roc_auc_score(y[paper] > 1, base[paper])
print(f"v4a {b_s:.4f} test-mix {b_m:.4f} AUC {b_auc:.4f}")

OOFD = ROOT / "artifacts" / "oof"
slots = {"ft_rank": re.compile(r"^ft_rank_(gpu|bt|bt2|kd50|lambda|pf|rc[A-D]|tapt|vb|vby)_oof\.npy$"),
         "ft_rank_bges": re.compile(r"^ft_rank_(gpu_bges|bges_(bt|bt2|kd50|lambda|pf|rc[A-D]|tapt|vb|vby))_oof\.npy$")}
rows = []
for slot, pat in slots.items():
    for f in sorted(OOFD.iterdir()):
        if not pat.match(f.name):
            continue
        raw = np.load(f)
        if raw.shape != y.shape or not np.isfinite(raw).all():
            continue
        cc = {"oof": dict(c["oof"]), "is_paper_train": c["is_paper_train"]}
        cc["oof"][slot] = 1.0 + V.ordinal_calibrate_oof(raw, y, folds, zscore_per_fold=True, C=10.0) @ ow
        vec = E.blend(cc, cfg["weights"], "oof")
        s = E.crossfit_score(vec, y, folds, ids)[0]
        m = XS.crossfit(vec, y, folds, ids, w_eval=w_mix)["score"]
        a = roc_auc_score(y[paper] > 1, vec[paper])
        rows.append(dict(slot=slot, variant=f.name[:-8], d_std=s - b_s, d_mix=m - b_m, d_auc=a - b_auc))
        print(f"{slot:13s} <- {f.name[:-8]:22s} d_std {s - b_s:+.4f} d_mix {m - b_m:+.4f} d_auc {a - b_auc:+.4f}  [{time.time() - t0:.0f}s]", flush=True)

d = np.array([r["d_std"] for r in rows]); dm = np.array([r["d_mix"] for r in rows]); da = np.array([r["d_auc"] for r in rows])
summary = dict(n=len(rows), sd_std=float(d.std(ddof=1)), mean_std=float(d.mean()), max_std=float(d.max()),
               sd_mix=float(dm.std(ddof=1)), sd_auc=float(da.std(ddof=1)), corr_std_mix=float(np.corrcoef(d, dm)[0, 1]))
rng = np.random.default_rng(0)
for n_try in (5, 10, 15, 20):  # expected best delta among n_try null variants (normal with the observed SD, mean 0)
    summary[f"expected_max_of_{n_try}"] = float(np.mean(rng.normal(0, summary["sd_std"], (20000, n_try)).max(1)))
print(json.dumps(summary, indent=1))
(OUT / "receipt.json").write_text(json.dumps(dict(v4a=dict(score=b_s, testmix=b_m, auc=b_auc), rows=rows, summary=summary), indent=1),
                                  encoding="utf-8")
