"""Fold-seed robustness check: rebuild the OOF inputs of v3a / v3c on a different 5-fold split.

All earlier comparisons use one split (StratifiedKFold random_state = crossfit.SEED = 42, the "seed-0 folds").
This script prepares an artifacts tree whose folds.npy comes from random_state = --fold-seed instead; the fit
seeds (fold k: SEED + k [+ offset], full train: SEED) and all model settings stay the same. Nothing in
src/ or in a container changes: the split is patched in this process only.

  prepare  run with DM_ARTIFACTS=<new dir>. Copies the fold-independent inputs from --src (default
           artifacts/oof of the repo): the full-train fit of the baseline (parts/base_-1.npz) and, per
           ranking fine-tune in --rank, <name>_test.npy + <name>_meta.json; copies the cached title
           embeddings from the parent of --src; then builds the baseline OOF components (ridge, svr,
           knn, logit) on the new split (reading_priority.oof.build(["base"])) and writes folds.npy.
  Then, with the same DM_ARTIFACTS: scripts/finetune_rank.py [--tag T --model M ...] without --test
  (OOF folds only; they read folds.npy) and score with experiments/eval_variants.py, e.g.
           eval_variants.py --combo ft_rank,ft_rank_s100,ft_rank_bges --boot 100      (v3c vs v3a)
           eval_variants.py --ref v3c --add ft_rank_bgel_f12:1 --boot 100

Usage:  DM_ARTIFACTS=artifacts_fs1 uv run --frozen python experiments/multiseed_folds.py prepare --fold-seed 1
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reading_priority import crossfit, oof  # noqa: E402
from reading_priority.data import ARTIFACTS, OOF  # noqa: E402

RANK = ["ft_rank", "ft_rank_s100", "ft_rank_bges", "ft_rank_bgel_f12"]


def patch_folds(fold_seed):
    def make_folds(tr, y):
        return list(StratifiedKFold(crossfit.N_FOLDS, shuffle=True, random_state=fold_seed).split(tr, y))
    crossfit.make_folds = make_folds
    oof.make_folds = make_folds  # imported by name in reading_priority.oof


def prepare(args):
    src = Path(args.src).resolve()
    out = Path(OOF).resolve()
    if out == src:
        sys.exit(f"ERROR: DM_ARTIFACTS points at the source cache {src}; set it to a new folder.")
    (out / "parts").mkdir(parents=True, exist_ok=True)
    for f in sorted(src.parent.glob("emb_*_title.npy")):
        if "Qwen" not in f.name and not (Path(ARTIFACTS) / f.name).exists():
            shutil.copy2(f, Path(ARTIFACTS) / f.name)
    shutil.copy2(src / "parts" / "base_-1.npz", out / "parts" / "base_-1.npz")
    for n in args.rank:
        for suf in ("_test.npy", "_meta.json"):
            if (src / f"{n}{suf}").exists():
                shutil.copy2(src / f"{n}{suf}", out / f"{n}{suf}")
    patch_folds(args.fold_seed)
    oof.build(["base"])
    ref = np.load(src / "folds.npy")
    new = np.load(out / "folds.npy")
    same = sum(np.array_equal(np.where(ref == k)[0], np.where(new == j)[0])
               for k in range(crossfit.N_FOLDS) for j in range(crossfit.N_FOLDS))
    assert same == 0, "the new split repeats a fold of the reference split"
    meta = json.loads((out / "meta.json").read_text())
    meta["fold_seed"] = args.fold_seed
    meta["folds"] = "StratifiedKFold(n_folds, shuffle=True, random_state=fold_seed).split(train, Label)"
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"prepared {out} with fold seed {args.fold_seed}; next: finetune_rank.py (no --test) for {args.rank}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--fold-seed", type=int, required=True)
    p.add_argument("--src", default=str(ROOT / "artifacts" / "oof"))
    p.add_argument("--rank", nargs="+", default=RANK)
    args = ap.parse_args()
    if args.cmd == "prepare":
        if args.fold_seed == crossfit.SEED:
            sys.exit(f"ERROR: fold seed {crossfit.SEED} is the reference split")
        prepare(args)


if __name__ == "__main__":
    main()
