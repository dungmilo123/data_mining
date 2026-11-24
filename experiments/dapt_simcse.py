"""Unsupervised domain adaptation of all-MiniLM-L6-v2 with SimCSE before the ranking fine-tune (no LLM, no labels).

SimCSE (Gao et al. 2021, unsupervised): every sentence is encoded twice with dropout active; the two views
are positives, the other sentences of the batch negatives (InfoNCE over cosine similarity / temperature).
Mean pooling, as reading_priority.finetune. The corpus holds only text, never labels:
  t   "<venue> | <title>" of all 3,090 train + test rows (the fine-tune's input format)
  ta  t plus the abstract sentences of all rows (enriched `abstract` column, ~90% filled; sentences of
      5-60 words). Abstracts hurt as model *inputs*; here they only adapt the encoder to the domain.
Test titles/abstracts are unlabelled text (transductive, like experiments/exp_semisup.py); held-out fold
text enters the OOF fits the same way, label-free.

Output: <ARTIFACTS>/models/minilm_simcse_<corpus>/ (HF save_pretrained: config, weights, tokenizer), then e.g.
    python scripts/finetune_rank.py --tag simcse_ta --model <ARTIFACTS>/models/minilm_simcse_ta
Settings fixed before scoring: batch 64, lr 3e-5, temperature 0.05, max_len 64, linear warm-up 10% then decay,
seed 0; epochs 1 (ta) / 3 (t).

Usage (GPU recommended):  python experiments/dapt_simcse.py --corpus ta [--epochs 1]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reading_priority.data import ARTIFACTS  # noqa: E402
from reading_priority.device import get_device  # noqa: E402
from reading_priority.finetune import FT_MODEL  # noqa: E402

BS, LR, TEMP, MAX_LEN, SEED = 64, 3e-5, 0.05, 64, 0
DATA = ROOT / "datasets"


def corpus(kind):
    frames = [pd.read_csv(DATA / f"{s}_enriched_reviewed_v3.csv") for s in ("train", "test")]
    df = pd.concat(frames, ignore_index=True)
    texts = (df["venue"].fillna("") + " | " + df["title"].fillna("")).tolist()
    if kind == "ta":
        for a in df["abstract"].fillna(""):
            for s in re.split(r"(?<=[.!?])\s+", str(a)):
                if 5 <= len(s.split()) <= 60:
                    texts.append(s.strip())
    return list(dict.fromkeys(t for t in texts if t.strip()))  # dedupe, keep order


def pool(model, batch):
    h = model(**batch).last_hidden_state
    m = batch["attention_mask"].unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", choices=["t", "ta"], required=True)
    ap.add_argument("--epochs", type=int, default=None, help="default: 1 for ta, 3 for t")
    args = ap.parse_args()
    epochs = args.epochs or (1 if args.corpus == "ta" else 3)
    t0 = time.time()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = get_device()
    texts = corpus(args.corpus)
    tok = AutoTokenizer.from_pretrained(FT_MODEL)
    model = AutoModel.from_pretrained(FT_MODEL).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = epochs * (len(texts) // BS)
    warm = max(1.0, 0.1 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / warm) * max(0.0, (steps - s) / (steps - warm)))
    print(f"corpus {args.corpus}: {len(texts)} texts, {epochs} epochs, {steps} steps on {dev}", flush=True)
    model.train()
    losses = []
    for ep in range(epochs):
        perm = rng.permutation(len(texts))
        for i in range(0, len(perm) - BS + 1, BS):  # full batches only (in-batch negatives)
            b = tok([texts[j] for j in perm[i:i + BS]], padding=True, truncation=True, max_length=MAX_LEN,
                    return_tensors="pt")
            b = {k: v.to(dev) for k, v in b.items()}
            z1 = torch.nn.functional.normalize(pool(model, b), dim=-1)
            z2 = torch.nn.functional.normalize(pool(model, b), dim=-1)  # second dropout view
            logits = z1 @ z2.T / TEMP
            loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(z1), device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        print(f"epoch {ep}: mean loss {np.mean(losses[-(len(texts) // BS):]):.4f}", flush=True)
    out = Path(ARTIFACTS) / "models" / f"minilm_simcse_{args.corpus}"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "dapt_meta.json").write_text(json.dumps(
        {"base": FT_MODEL, "method": "unsupervised SimCSE", "corpus": args.corpus, "n_texts": len(texts),
         "epochs": epochs, "batch_size": BS, "lr": LR, "temperature": TEMP, "max_len": MAX_LEN, "seed": SEED},
        indent=1))
    print(f"saved {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
