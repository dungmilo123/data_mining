"""Compute and cache sentence embeddings of paper titles (train + test).

Usage: uv run --frozen python scripts/embed.py [model_name ...]   # default: EMB_MODELS used by baseline.py
Writes artifacts/emb_<short>_<field>.npy with rows in train order followed by test order.
Models are downloaded from the Hugging Face Hub on first use (~4 GB total), at the revisions pinned in hub.py.
"""
import argparse
import sys

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from .data import ARTIFACTS, TEST_ENRICHED, TRAIN_ENRICHED
from .device import get_device
from .hub import REVISIONS

CACHE = ARTIFACTS
FIELDS = ["title"]  # "tabs" (title+abstract) was tested and did not help
EMB_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/allenai-specter",
    "BAAI/bge-base-en-v1.5",
    "BAAI/bge-large-en-v1.5",
    "intfloat/e5-large-v2",
]


def texts(field):
    tr = pd.read_csv(TRAIN_ENRICHED)
    te = pd.read_csv(TEST_ENRICHED)
    df = pd.concat([tr, te], ignore_index=True)
    if field == "title":
        return df["title"].fillna("").tolist()
    if field == "tabs":  # title + abstract
        return (df["title"].fillna("") + ". " + df["abstract"].fillna("")).tolist()
    raise ValueError(field)


def path(model, field):
    return CACHE / f"emb_{model.split('/')[-1]}_{field}.npy"


def embed(model, field="title"):
    p = path(model, field)
    if p.exists():
        return np.load(p)
    CACHE.mkdir(parents=True, exist_ok=True)
    m = SentenceTransformer(model, device=get_device(), revision=REVISIONS.get(model))
    e = m.encode(texts(field), batch_size=32, show_progress_bar=False, normalize_embeddings=True)
    np.save(p, e.astype(np.float32))
    return e


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cache title embeddings in artifacts/emb_<model>_title.npy.")
    ap.add_argument("models", nargs="*", help=f"Hugging Face model names (default: {' '.join(EMB_MODELS)})")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    for name in args.models or EMB_MODELS:
        for f in FIELDS:
            print(name, f, embed(name, f).shape, flush=True)
