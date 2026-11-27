"""abstract-view, step 1 (GPU env): embed "title + abstract" (train rows, then test rows) with 4 encoders.
bge-large-en-v1.5 and e5-large-v2 ("passage: " prefix) via sentence-transformers, max 512 tokens; SciNCL and SPECTER2-base
as "title [SEP] abstract" with CLS pooling (their training format). The abstract is used only when it is longer than 80
characters and differs from the title (89.7% of rows); otherwise the title alone.
Run from the working-copy root:
  HF_HUB_OFFLINE=1 uv run --project experiments/gpu --frozen python experiments/exp_abstract_view_embed.py
Output: artifacts/experiments/abstract-view/tabs_<name>.npy (about 3 min on an RTX 4050).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(os.environ.get("DM_ROOT", ".")).resolve()
OUT = ROOT / "artifacts" / "experiments" / "abstract-view"
OUT.mkdir(parents=True, exist_ok=True)
tr = pd.read_csv(ROOT / "datasets" / "train_enriched_reviewed_v3.csv")
te = pd.read_csv(ROOT / "datasets" / "test_enriched_reviewed_v3.csv")
df = pd.concat([tr, te], ignore_index=True)
title = df.title.fillna("").str.strip()
abst = df.abstract.fillna("").str.strip()
use = (abst.str.len() > 80) & (abst.str.lower() != title.str.lower())
print("rows with a usable abstract:", round(float(use.mean()), 3))
np.save(OUT / "abs_usable.npy", use.to_numpy())
dev = "cuda" if torch.cuda.is_available() else "cpu"

for name, (hf, prefix) in {"bge-large": ("BAAI/bge-large-en-v1.5", ""),
                           "e5-large": ("intfloat/e5-large-v2", "passage: ")}.items():
    p = OUT / f"tabs_{name}.npy"
    if p.exists():
        continue
    m = SentenceTransformer(hf, device=dev)
    m.max_seq_length = 512
    txt = [prefix + t + (". " + a if u else "") for t, a, u in zip(title, abst, use)]
    e = m.encode(txt, batch_size=16, show_progress_bar=False, normalize_embeddings=True)
    np.save(p, e.astype(np.float32))
    print(name, e.shape, flush=True)
    del m
    torch.cuda.empty_cache()

for name, hf in {"scincl": "malteos/scincl", "specter2": "allenai/specter2_base"}.items():
    p = OUT / f"tabs_{name}.npy"
    if p.exists():
        continue
    tok = AutoTokenizer.from_pretrained(hf)
    mdl = AutoModel.from_pretrained(hf).to(dev).eval().half()
    txt = [t + tok.sep_token + (a if u else "") for t, a, u in zip(title, abst, use)]
    embs = []
    with torch.no_grad():
        for i in range(0, len(txt), 16):
            b = tok(txt[i:i + 16], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            embs.append(mdl(**b).last_hidden_state[:, 0].float().cpu().numpy())
    e = np.concatenate(embs)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    np.save(p, e.astype(np.float32))
    print(name, e.shape, flush=True)
    del mdl
    torch.cuda.empty_cache()
