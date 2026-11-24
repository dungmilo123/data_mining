"""Ranking fine-tune (reading_priority.rankloss, unchanged) with light title augmentation during training (no LLM).

Only training batches are augmented (FineTuned._enc while the model is in train mode; predictions are on the
clean text). Per text "<venue> | <title>", the venue part is kept and the title words are perturbed:
  - each word dropped with probability P_DROP (only if the title has >= MIN_WORDS words; at least 3 stay),
  - with probability P_SWAP one random adjacent word pair swapped.
A fresh view is drawn each time a text is batched (every epoch). The augmentation RNG is seeded with the fit
seed + 7919, so runs are reproducible. Settings fixed before scoring: P_DROP 0.1, P_SWAP 0.1, MIN_WORDS 4.
They are added to <name>_meta.json under "augment", so rankloss.check_meta refuses mixing with other runs.

Usage (same flags as scripts/finetune_rank.py; --tag is required):
    DM_THREADS=2 uv run --frozen python experiments/finetune_rank_aug.py --tag aug [--test]
"""
import os
import sys
from pathlib import Path

THREADS = int(os.environ.get("DM_THREADS", 4))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(THREADS)

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority import finetune, rankloss  # noqa: E402

P_DROP, P_SWAP, MIN_WORDS, RNG_SALT = 0.1, 0.1, 4, 7919
AUGMENT = {"p_drop": P_DROP, "p_swap": P_SWAP, "min_words": MIN_WORDS, "rng_salt": RNG_SALT}


def augment(text, rng):
    venue, sep, title = text.partition(" | ")
    if not sep:
        venue, title = "", text
    w = title.split()
    if len(w) >= MIN_WORDS:
        keep = rng.random(len(w)) >= P_DROP
        if keep.sum() >= 3:
            w = [x for x, k in zip(w, keep) if k]
    if len(w) >= 2 and rng.random() < P_SWAP:
        i = int(rng.integers(len(w) - 1))
        w[i], w[i + 1] = w[i + 1], w[i]
    return f"{venue}{sep}{' '.join(w)}"


_orig_enc = finetune.FineTuned._enc
_orig_settings = rankloss.settings


def _enc(self, texts):
    if getattr(self, "model", None) is not None and self.model.training:
        rng = self.__dict__.get("_aug_rng")
        if rng is None:
            rng = self._aug_rng = np.random.default_rng(self.seed + RNG_SALT)
        texts = [augment(t, rng) for t in texts]
    return _orig_enc(self, texts)


def settings(args, name):
    cfg = _orig_settings(args, name)
    cfg["augment"] = AUGMENT
    return cfg


def main():
    if "--tag" not in sys.argv:
        sys.exit("ERROR: --tag is required (augmented runs must not write ft_rank)")
    finetune.FineTuned._enc = _enc
    rankloss.settings = settings  # looked up as a module global by rankloss._run / check_meta
    rankloss.main()


if __name__ == "__main__":
    main()
