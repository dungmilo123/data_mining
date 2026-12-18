"""Title embeddings from the SPECTER2 task adapters (proximity and regression) on specter2_base.

The adapters need the `adapters` package, which pins an older transformers, so run this script in an
ephemeral overlay instead of the project environment:

    uv run --frozen --with adapters==1.3.0 python scripts/embed_specter2_adapters.py

Input: the enriched train + test titles (same rows and order as scripts/embed.py), HTML entities decoded and
whitespace collapsed. Output: artifacts/emb_specter2-<adapter>_title.npy, [CLS] vectors (not normalized), train
rows first, then test. Model revisions are pinned below. CPU takes a few minutes per adapter.
"""
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from adapters import AutoAdapterModel
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority.data import ARTIFACTS, TEST_ENRICHED, TRAIN_ENRICHED  # noqa: E402

BASE = ("allenai/specter2_base", "3447645e1def9117997203454fa4495937bfbd83")
ADAPTERS = {
    "proximity": ("allenai/specter2", "2081559630a80fc5851d8f798a05ba81e9468089"),
    "regression": ("allenai/specter2_regression", "a9d105def7a081c8f7c5a88ab4145646901c6003"),
}


def titles():
    df = pd.concat([pd.read_csv(TRAIN_ENRICHED), pd.read_csv(TEST_ENRICHED)], ignore_index=True)
    return [" ".join(html.unescape(str(t)).split()) for t in df["title"].fillna("")]


def path(adapter):
    return ARTIFACTS / f"emb_specter2-{adapter}_title.npy"


def main():
    torch.manual_seed(0)
    text = titles()
    tok = AutoTokenizer.from_pretrained(BASE[0], revision=BASE[1])
    for name, (repo, rev) in ADAPTERS.items():
        if path(name).exists():
            continue
        model = AutoAdapterModel.from_pretrained(BASE[0], revision=BASE[1])
        model.load_adapter(repo, source="hf", load_as=name, set_active=True, revision=rev)
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(text), 32):
                enc = tok(text[i:i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt")
                out.append(model(**enc).last_hidden_state[:, 0, :].numpy())
        e = np.concatenate(out).astype(np.float32)
        np.save(path(name), e)
        print(name, e.shape)


if __name__ == "__main__":
    main()
