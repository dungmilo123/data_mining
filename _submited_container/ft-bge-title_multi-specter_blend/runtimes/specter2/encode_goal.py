"""Standalone SPECTER2 encoding helper for goal-mode feature blocks.

Loads the pinned local base model and an adapter from the Change 10 asset
bundle, encodes supplied texts with CLS pooling, and writes an npz cache. This
is a feature extractor only: no labels, no fitting.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from adapters import AutoAdapterModel
from transformers import AutoTokenizer

ASSETS = Path(__file__).resolve().parents[4] / 'artifacts' / 'change10' / 'assets-v1' / 'models'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='JSON {"rows": [{"id", "text"}]}')
    parser.add_argument('--output', required=True)
    parser.add_argument('--adapter', default='classification')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    rows = json.loads(Path(args.input).read_text(encoding='utf-8'))['rows']
    tokenizer = AutoTokenizer.from_pretrained(str(ASSETS / 'base'), local_files_only=True)
    model = AutoAdapterModel.from_pretrained(str(ASSETS / 'base'), local_files_only=True,
                                             torch_dtype=torch.float32)
    key = args.adapter
    loaded = model.load_adapter(str(ASSETS / key), load_as=key, set_active=True)
    if loaded != key:
        raise RuntimeError('adapter identity mismatch')
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    tokenizer.truncation_side = 'right'

    started = time.time()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            chunk = rows[start:start + args.batch_size]
            texts = [row['text'] + tokenizer.sep_token for row in chunk]
            inputs = tokenizer(texts, padding=True, truncation=True,
                               max_length=args.max_length, add_special_tokens=True,
                               return_token_type_ids=False, return_tensors='pt')
            hidden = model(**inputs).last_hidden_state
            pooled = hidden[:, 0, :]
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.numpy().astype(np.float32))
    matrix = np.vstack(vectors)
    if not np.isfinite(matrix).all():
        raise RuntimeError('non-finite vectors')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, ids=np.array([row['id'] for row in rows]), vectors=matrix)
    print(json.dumps({'rows': len(rows), 'dimension': int(matrix.shape[1]),
                      'wall_seconds': round(time.time() - started, 1)}))


if __name__ == '__main__':
    main()
