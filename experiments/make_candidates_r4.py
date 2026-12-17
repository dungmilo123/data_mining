"""Write two test files (round 4, ideas from the other team's repo, own code) to artifacts/experiments/candidates/:

  v3d_spec2ad_b0w2.csv   v3d + spec2ad_mean_b0 at weight 2   (best mean cross-fit S over fold splits 42 / 1 / 2)
  v3d_spec2ad_b05w1.csv  v3d + spec2ad_mean_b05 at weight 1  (best on the seed-42 split; bootstrap win 87%)

spec2ad_*: experiments/exp_spec2_adapters.py (SVR on the mean RBF kernel of the SPECTER2 proximity + regression
adapter title embeddings from scripts/embed_specter2_adapters.py), calibrated like the ranking members
(crossfit.calibrate_oof / calibrate_test). Cutoff: baseline.best_cutoff on the full OOF blend, as the containers.
Evidence: experiments/exp_multisplit_candidates.py (mean dS vs v3d +0.0009 / -0.0000: within noise).

Usage:  uv run --frozen python experiments/make_candidates_r4.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_candidates_r3 import OUT, V3D, V3D_DIR, order_key, to_sub  # noqa: E402
from reading_priority import crossfit  # noqa: E402
from reading_priority.data import OOF, md5, write_submission  # noqa: E402

import pandas as pd  # noqa: E402

CANDS = {"v3d_spec2ad_b0w2": ("spec2ad_mean_b0", 2.0), "v3d_spec2ad_b05w1": ("spec2ad_mean_b05", 1.0)}


def main():
    cfg = V3D.load_config(V3D_DIR)
    c = V3D.load_components(cfg)
    w = dict(cfg["weights"])
    v3d_sub, _, _ = to_sub(c, w)
    committed = pd.read_csv(V3D_DIR / cfg["output"])
    assert order_key(committed) == order_key(v3d_sub), "v3d rebuild differs from the container CSV"
    OUT.mkdir(parents=True, exist_ok=True)
    for tag, (name, wt) in CANDS.items():
        raw_oof, raw_te = np.load(OOF / f"{name}_oof.npy"), np.load(OOF / f"{name}_test.npy")
        assert raw_oof.shape == c["y"].shape and raw_te.shape == c["ids_test"].shape
        c["oof"][name] = crossfit.calibrate_oof(raw_oof, c["y"], c["folds"])
        c["test"][name] = crossfit.calibrate_test(raw_oof, raw_te, c["y"], c["folds"])[0]
        sub, cut, _ = to_sub(c, dict(w, **{name: wt}))
        path = OUT / f"{tag}.csv"
        write_submission(sub, path, distinct=True)
        new, old = sub["priority"] > 0, committed["priority"] > 0
        print(f"{tag}: cutoff {cut:.3f}, positives {int(new.sum())}, vs v3d shared {(new & old).sum()} "
              f"only new {(new & ~old).sum()} only v3d {(~new & old).sum()}  md5 {md5(path)}")


if __name__ == "__main__":
    main()
