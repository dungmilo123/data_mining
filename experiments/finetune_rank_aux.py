"""Ranking fine-tune (reading_priority.rankloss, unchanged otherwise) plus an auxiliary binary loss on the
"do not read" boundary (rating 1 vs > 1), which the competition score depends on most (no LLM).

Loss per batch:  pairwise_loss(s, y) + AUX_WEIGHT * BCEWithLogits(a * s + b, 1[y > 1]),
where s is the model's scalar output (same encoder, pooling and head as finetune.py) and a, b are two extra
learnable scalars. Init a = 1.0, b = -a * mean(y of the training fold): head.bias starts at the same mean, so
the BCE threshold starts at the label mean instead of s = 0. a and b get their own AdamW param group
(lr AUX_LR = 1e-2, weight decay 0, same warm-up/decay schedule); the encoder + head group is exactly that of
FineTuned.fit (lr 3e-5, weight decay 0.01). Predictions are s, as in the ranking fine-tune (a and b are
only used in the loss).

AuxRankFineTuned replaces rankloss.RankFineTuned. Its fit() is FineTuned.fit line by line (seeding,
tokenizer, finetune._Reg / _FrozenReg with --freeze, finetune._texts, head-bias init, batch order,
schedule) except for the extra param group and the loss. Everything else is rankloss.main unchanged (model,
batch 16, 4 epochs, lr 3e-5, text "<venue> | <title>", seeds, folds from <ARTIFACTS>/oof/folds.npy, resume
from tmp files, --test full-train fit, --smoke). rankloss.settings is wrapped to add "aux_weight",
"aux_init", "aux_lr" (and loss "pairwise+aux_bce") to <name>_meta.json, so rankloss.check_meta refuses to
resume from, or add a test file to, a run with other aux settings.

Flags: all of scripts/finetune_rank.py (--test, --smoke, --tag, --model, --seed-offset, --boundary, --text,
--freeze), plus
  --aux-weight W   weight of the auxiliary BCE term (default 0.5; >= 0)
--tag defaults to "aux" here (outputs never go to ft_rank).
Output: <ARTIFACTS>/oof/ft_rank_<tag>_oof.npy, ft_rank_<tag>_test.npy (--test), ft_rank_<tag>_meta.json,
        tmp_ft_rank_<tag>_fold<k>.npy (per-fold resume files).

Usage (Colab T4; locally the same with uv run --frozen python):
    python experiments/finetune_rank_aux.py --tag aux
    python experiments/finetune_rank_aux.py --tag aux --test
"""
import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

THREADS = int(os.environ.get("DM_THREADS", 4))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(THREADS)

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority import finetune, rankloss  # noqa: E402

AUX_WEIGHT, AUX_A0, AUX_LR, DEFAULT_TAG = 0.5, 1.0, 1e-2, "aux"
AUX_INIT = "b=-mean(y)"  # with a = AUX_A0 = 1.0: b = -AUX_A0 * mean(y of the training rows)


def aux_loss(pred, target, a, b, weight):
    """pairwise_loss(pred, target) + weight * BCEWithLogits(a * pred + b, 1[target > 1])."""
    F = torch.nn.functional
    bce = F.binary_cross_entropy_with_logits(a * pred + b, (target > 1).to(pred.dtype))
    return rankloss.pairwise_loss(pred, target) + weight * bce


class AuxRankFineTuned(rankloss.RankFineTuned):
    """RankFineTuned with the auxiliary boundary BCE added; a, b are kept in self.aux_a / self.aux_b."""
    aux_weight = AUX_WEIGHT  # set from --aux-weight by parse_args

    def fit(self, df, y):
        # = finetune.FineTuned.fit, except: aux_a/aux_b + their param group, and the loss.
        F = torch.nn.functional
        pl = rankloss.pairwise_loss
        pl.batches = pl.pairs = pl.empty = 0
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.tok = finetune.AutoTokenizer.from_pretrained(self.name)
        self.model = finetune._Reg(self.name).to(self.device)  # _Reg, or rankloss._FrozenReg with --freeze
        texts, y = finetune._texts(df), np.asarray(y, dtype=np.float32)
        with torch.no_grad():
            self.model.head.bias.fill_(float(y.mean()))
        # Constant init (no RNG draw): BCE threshold a*s + b = 0 starts at s = mean(y) = head.bias.
        self.aux_a = torch.nn.Parameter(torch.tensor(AUX_A0, device=self.device))
        self.aux_b = torch.nn.Parameter(torch.tensor(-AUX_A0 * float(y.mean()), device=self.device))
        opt = torch.optim.AdamW([
            {"params": list(self.model.parameters())},  # the group of FineTuned.fit (lr LR, wd 0.01)
            {"params": [self.aux_a, self.aux_b], "lr": AUX_LR, "weight_decay": 0.0},
        ], lr=finetune.LR, weight_decay=0.01)
        steps = finetune.EPOCHS * int(np.ceil(len(texts) / finetune.BS))
        warm = 0.1 * steps  # linear warm-up, then linear decay to 0 (applies to both groups)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, s / warm) * max(0.0, (steps - s) / (steps - warm)))
        self.model.train()
        for _ in range(finetune.EPOCHS):
            perm = rng.permutation(len(texts))
            for i in range(0, len(perm), finetune.BS):
                idx = perm[i:i + finetune.BS]
                pred = self.model(self._enc([texts[j] for j in idx]))
                loss = aux_loss(pred, torch.from_numpy(y[idx]).to(self.device),
                                self.aux_a, self.aux_b, self.aux_weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        self.model.eval()
        return self


_orig_parse_args = rankloss.parse_args
_orig_settings = rankloss.settings


def parse_args(argv=None):
    pre = argparse.ArgumentParser(prog="finetune_rank_aux.py", add_help=False)
    pre.add_argument("--aux-weight", type=float, default=AUX_WEIGHT,
                     help=f"weight of the auxiliary BCE term (default {AUX_WEIGHT})")
    ns, rest = pre.parse_known_args(sys.argv[1:] if argv is None else argv)
    if "-h" in rest or "--help" in rest:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
            _orig_parse_args(["--help"])
        text = buf.getvalue().replace("[-h]", "[-h] [--aux-weight W]", 1)
        text = text.replace("Ranking-loss fine-tune (see reading_priority/rankloss.py).",
                            "Ranking fine-tune + auxiliary y>1 BCE (see experiments/finetune_rank_aux.py).")
        text = text.replace("(default: ft_rank)", "(default: aux -> ft_rank_aux)")
        print(text.rstrip())
        print(f"  --aux-weight W        weight of the auxiliary BCE term (default {AUX_WEIGHT}; >= 0)")
        sys.exit(0)
    if ns.aux_weight < 0:
        sys.exit("ERROR: --aux-weight must be >= 0")
    args = _orig_parse_args(rest)
    args.aux_weight = ns.aux_weight
    AuxRankFineTuned.aux_weight = ns.aux_weight
    return args


def settings(args, name):
    cfg = _orig_settings(args, name)
    cfg["loss"] = "pairwise+aux_bce"
    cfg["aux_weight"] = getattr(args, "aux_weight", AUX_WEIGHT)
    cfg["aux_init"] = AUX_INIT
    cfg["aux_lr"] = AUX_LR
    return cfg


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--tag" not in argv and not any(a.startswith("--tag=") for a in argv):
        argv += ["--tag", DEFAULT_TAG]
    # rankloss.main / _run look these up as module globals; restored afterwards.
    saved = (rankloss.parse_args, rankloss.settings, rankloss.RankFineTuned)
    rankloss.parse_args, rankloss.settings, rankloss.RankFineTuned = parse_args, settings, AuxRankFineTuned
    try:
        return rankloss.main(argv)
    finally:
        rankloss.parse_args, rankloss.settings, rankloss.RankFineTuned = saved


if __name__ == "__main__":
    main()
