"""Write ONE exploratory test file (NOT a container; not a submission candidate under policy.md) to
artifacts/experiments/candidates/v3d_spec2.csv.

  v3d_spec2.csv   v3d (_submited_container/rank-ft-3avg-bgel_ensemble: v3c weights + ft_rank_bgel_f12 at 1.0) plus
                  ft_rank_spec2 (ranking fine-tune of allenai/specter2_base, scripts/finetune_rank.py --tag spec2) at
                  weight 1.0, calibrated like the other ranking members (crossfit.calibrate_oof / calibrate_test).
                  Cutoff: baseline.best_cutoff on the full OOF blend (as the containers).

Evidence (seed-42 folds): cross-fit 0.6626 vs v3d 0.6620 (+0.0006), paired bootstrap +0.0007 +- 0.0027 (wins 67%),
2 of 5 folds worse than v3d. It FAILS the pre-declared rule (at most 1 fold worse) and is within noise. The fold-seed
check (StratifiedKFold seeds 1 and 2) is pending: no Colab T4 was available (2026-11-26,
artifacts/experiments/multiseed/spec2_robustness.log). v3c stays the main submission.

The v3d part is built with the v3d container's own package (rank_ft3l.blend, imported read-only) and asserted to
reproduce the committed rank-ft-3avg-bgel_ensemble.csv (same selection and order; md5 reported). No model is loaded:
only cached artifacts/oof/*.npy predictions are blended.

Usage:  DM_THREADS=2 uv run --frozen python experiments/make_candidates_r3.py
"""
import os
import sys
from pathlib import Path

THREADS = os.environ.get("DM_THREADS", "2")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = THREADS

import hashlib  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V3D_DIR = ROOT / "_submited_container" / "rank-ft-3avg-bgel_ensemble"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(V3D_DIR))
from reading_priority import baseline as B  # noqa: E402
from reading_priority import crossfit  # noqa: E402
from reading_priority import rankloss  # noqa: E402
from reading_priority.data import OOF, load_test, md5, submission_bytes, write_submission  # noqa: E402
from rank_ft3l import blend as V3D  # noqa: E402  (read only)
import v3c_harness as H  # noqa: E402

OUT = ROOT / "artifacts" / "experiments" / "candidates"
EXTRA = "ft_rank_spec2"
EXTRA_SETTINGS = {"model": "allenai/specter2_base", "seed_offset": 0, "boundary": 0.0, "text": "venue"}


def to_sub(c, w):
    """(submission frame, cutoff, OOF blend) exactly as rank_ft3l.blend.build."""
    oof_pred = crossfit.blend(c, w, "oof")
    cut = B.best_cutoff(c["ids_train"], oof_pred, c["y"], crossfit.SEED)
    pred = crossfit.blend(c, w, "test")
    test_ids = load_test(usecols=["id"])["id"]
    assert (test_ids.astype(str).to_numpy() == c["ids_test"]).all()
    return pd.DataFrame({"id": test_ids, "priority": B.to_priority(pred, cut).round(6)}), cut, oof_pred


def order_key(sub):
    """Selected ids in metric order (priority descending, ties by id as text)."""
    s = sub[sub["priority"] > 0].assign(sid=sub["id"].astype(str))
    return s.sort_values(["priority", "sid"], ascending=[False, True])["id"].tolist()


def main():
    cfg = V3D.load_config(V3D_DIR)
    c = V3D.load_components(cfg)  # refuses a ranking component whose meta differs from the v3d config
    w = dict(cfg["weights"])

    # 1. v3d must reproduce the committed container CSV
    v3d_sub, v3d_cut, _ = to_sub(c, w)
    committed = pd.read_csv(V3D_DIR / cfg["output"])
    assert (committed["id"].to_numpy() == v3d_sub["id"].to_numpy()).all()
    assert ((committed["priority"] > 0).to_numpy() == (v3d_sub["priority"] > 0).to_numpy()).all(), "v3d selection"
    assert order_key(committed) == order_key(v3d_sub), "v3d order"
    digest = hashlib.md5(submission_bytes(v3d_sub)).hexdigest()
    print(f"v3d rebuild: cutoff {v3d_cut:.3f}, same selection and order as {cfg['output']}; md5 {digest} "
          + ("== committed/expected" if digest == md5(V3D_DIR / cfg["output"]) == cfg["expected_md5"]
             else f"!= expected {cfg['expected_md5']} (max |diff| "
                  f"{np.abs(committed['priority'] - v3d_sub['priority']).max():.1e})"))

    # 2. + ft_rank_spec2 at weight 1
    bad = rankloss.meta_mismatch(EXTRA, EXTRA_SETTINGS)
    assert not bad, bad
    raw_oof, raw_te = np.load(OOF / f"{EXTRA}_oof.npy"), np.load(OOF / f"{EXTRA}_test.npy")
    assert raw_oof.shape == c["y"].shape and raw_te.shape == c["ids_test"].shape
    assert np.isfinite(raw_oof).all() and np.isfinite(raw_te).all()
    c["oof"][EXTRA] = crossfit.calibrate_oof(raw_oof, c["y"], c["folds"])
    c["test"][EXTRA], slope, icpt = crossfit.calibrate_test(raw_oof, raw_te, c["y"], c["folds"])
    print(f"{EXTRA} test calibration: label = {slope:.4f} * z + {icpt:.4f}")
    wn = dict(w, **{EXTRA: 1.0})
    sub, cut, oof_pred = to_sub(c, wn)

    ref = H.crossfit(crossfit.blend(c, w, "oof"), c["y"], c["folds"], c["ids_train"])
    r = H.crossfit(oof_pred, c["y"], c["folds"], c["ids_train"])
    print(f"cross-fit v3d       {ref['score']:.4f} Q {ref['Q']:.4f} R {ref['R']:.4f} folds "
          + " ".join(f"{v:.4f}" for v in ref["per_fold"]))
    print(f"cross-fit v3d_spec2 {r['score']:.4f} Q {r['Q']:.4f} R {r['R']:.4f} folds "
          + " ".join(f"{v:.4f}" for v in r["per_fold"]) + f"  ({r['score'] - ref['score']:+.4f} vs v3d, "
          f"{sum(a < b for a, b in zip(r['per_fold'], ref['per_fold']))} of 5 folds worse)")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v3d_spec2.csv"
    write_submission(sub, path, distinct=True)
    n = int((sub["priority"] > 0).sum())
    print(f"v3d_spec2: cutoff {cut:.3f}, positives {n} ({n / len(sub):.1%}) -> {path.relative_to(ROOT)}  "
          f"md5 {md5(path)}")

    from scipy.stats import spearmanr
    new, old = sub["priority"] > 0, committed["priority"] > 0
    print(f"v3d_spec2 vs v3d: Spearman {spearmanr(sub['priority'], committed['priority'])[0]:.3f}, "
          f"shared positives {(new & old).sum()}, only new {(new & ~old).sum()}, only v3d {(~new & old).sum()}")


if __name__ == "__main__":
    main()
