"""Unsupervised SimCSE domain adaptation of BGE-base on all visible titles.

Transductive and label-free: the corpus is every supplied title (2,494 train +
596 test); no rating is read. Two dropout views of each title are positives,
other titles in the batch negatives (Gao et al., 2021, arXiv:2104.08821).
Embeddings and the lowest ``--freeze`` layers stay fixed, as in the ft-title
recipe (all-layer training exceeded the 0.6 GPU-memory cap at batch 64).
The adapted encoder is saved for the unchanged ``ft-title`` fine-tune recipe.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

MODEL = 'BAAI/bge-base-en-v1.5'
REVISION = 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'


def titles(root):
    out = []
    for name in ('train.csv', 'test_formatted.csv'):
        with open(root / 'datasets' / name, encoding='utf-8', newline='') as handle:
            out.extend(row['title'] for row in csv.DictReader(handle))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--revision', default=REVISION)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--temperature', type=float, default=0.05)
    parser.add_argument('--max-length', type=int, default=64)
    parser.add_argument('--seed', type=int, default=20261106)
    parser.add_argument('--freeze', type=int, default=6)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.6)
    corpus = titles(root)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=args.revision)
    model = AutoModel.from_pretrained(MODEL, revision=args.revision).to(device)
    if args.freeze:
        for parameter in model.embeddings.parameters():
            parameter.requires_grad_(False)
        for layer in model.encoder.layer[:args.freeze]:
            for parameter in layer.parameters():
                parameter.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(args.seed)
    started, losses = time.time(), []
    model.train()  # dropout on: the two forward passes differ
    for epoch in range(args.epochs):
        order = torch.randperm(len(corpus), generator=generator).tolist()
        total, steps = 0.0, 0
        for start in range(0, len(order), args.batch_size):
            batch = [corpus[i] for i in order[start:start + args.batch_size]]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=args.max_length,
                            return_tensors='pt').to(device)
            a = nn.functional.normalize(model(**enc).last_hidden_state[:, 0], dim=-1)
            b = nn.functional.normalize(model(**enc).last_hidden_state[:, 0], dim=-1)
            logits = a @ b.T / args.temperature
            loss = nn.functional.cross_entropy(logits, torch.arange(len(batch), device=device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        losses.append(total / steps)
        print(json.dumps({'epoch': epoch + 1, 'loss': round(losses[-1], 5)}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    manifest = {'base': MODEL, 'revision': args.revision, 'objective': 'unsupervised SimCSE',
                'corpus_titles': len(corpus),
                'corpus_sha256': hashlib.sha256('\n'.join(corpus).encode()).hexdigest(),
                'hyper': {k: getattr(args, k) for k in ('epochs', 'batch_size', 'lr', 'temperature',
                                                         'max_length', 'seed', 'freeze')},
                'losses': losses, 'seconds': round(time.time() - started, 2),
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out / 'dapt-manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('losses', 'seconds')}))


if __name__ == '__main__':
    main()
