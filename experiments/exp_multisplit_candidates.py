"""Mean over the three fold splits (seed 42 = artifacts/oof, seeds 1 and 2 = artifacts/experiments/multiseed/art_fs*)
of cross-fit S, Spearman and AUC(y>1) for v3d plus extra members (calibrated with crossfit.calibrate_oof).
Members must exist in every split (experiments/exp_spec2_adapters.py / exp_ref_specter2.py with DM_ARTIFACTS).

Usage: uv run --frozen python experiments/exp_multisplit_candidates.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3c_harness as H  # noqa: E402
from reading_priority import crossfit as E  # noqa: E402

SPLITS = [E.OOF] + [E.ROOT / f"artifacts/experiments/multiseed/art_fs{s}/oof" for s in (1, 2)]
WD = json.loads((E.ROOT / "_submited_container/rank-ft-3avg-bgel_ensemble/config.json").read_text())["weights"]
RANK = [n for n in WD if n.startswith("ft_")]
CONFIGS = {
    "v3d": {},
    "+spec2ad_mean_b0@1": {"spec2ad_mean_b0": 1},
    "+spec2ad_mean_b0@2": {"spec2ad_mean_b0": 2},
    "+spec2ad_mean_b05@1": {"spec2ad_mean_b05": 1},
    "+spec2ad_mean_b05@2": {"spec2ad_mean_b05": 2},
    "+spec2ad_prox_b0@2": {"spec2ad_prox_b0": 2},
    "+ref_full@1 (theirs)": {"ref_full": 1},
    "ref_full alone (theirs)": None,
}


def main():
    rows = {k: [] for k in CONFIGS}
    for path in SPLITS:
        c = E.load_cache(path, components=[n for n in WD if n not in RANK])
        y, folds, ids = c["y"], c["folds"], c["ids_train"]
        extra = {n for cfg in CONFIGS.values() if cfg for n in cfg} | {"ref_full"}
        for n in RANK + sorted(extra):
            c["oof"][n] = E.calibrate_oof(np.load(Path(path) / f"{n}_oof.npy"), y, folds)
        for k, cfg in CONFIGS.items():
            p = c["oof"]["ref_full"] if cfg is None else E.blend(c, {**WD, **cfg}, "oof")
            rows[k].append((H.crossfit(p, y, folds, ids)["score"], spearmanr(p, y)[0], roc_auc_score(y > 1, p)))
    base = np.array(rows["v3d"])
    print(f"{'config':26s} {'S per split':26s} meanS   dS(vs v3d) min-dS  rho     AUC")
    for k, r in rows.items():
        r = np.array(r)
        d = r[:, 0] - base[:, 0]
        print(f"{k:26s} {' '.join(f'{v:.4f}' for v in r[:, 0]):26s} {r[:, 0].mean():.4f} {d.mean():+.4f}    "
              f"{d.min():+.4f} {r[:, 1].mean():.4f} {r[:, 2].mean():.4f}")


if __name__ == "__main__":
    main()
