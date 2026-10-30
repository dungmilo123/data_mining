"""Generic title encoder for goal-mode dense feature blocks (GPU runtime).

Encodes a JSON list of ``{"id", "text"}`` rows with a pinned sentence-transformers
model and writes an npz cache. Feature extraction only: no labels are read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision', default=None)
    parser.add_argument('--prefix', default='')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-length', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    rows = json.loads(Path(args.input).read_text(encoding='utf-8'))['rows']
    model = SentenceTransformer(args.model, revision=args.revision, device=args.device,
                                trust_remote_code=True)
    model.max_seq_length = args.max_length
    texts = [args.prefix + row['text'] for row in rows]
    started = time.time()
    vectors = model.encode(texts, batch_size=args.batch_size, convert_to_numpy=True,
                           normalize_embeddings=True, show_progress_bar=False)
    vectors = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(vectors).all():
        raise SystemExit('non-finite vector')
    ids = [str(row['id']) for row in rows]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, ids=np.array(ids), vectors=vectors)
    digest = hashlib.sha256(vectors.tobytes()).hexdigest()
    print(json.dumps({'npz': str(output), 'rows': len(ids), 'dim': int(vectors.shape[1]),
                      'model': args.model, 'prefix': args.prefix,
                      'vector_sha256': digest,
                      'wall_seconds': round(time.time() - started, 1)}))


if __name__ == '__main__':
    main()
