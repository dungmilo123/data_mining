"""Fixed-protocol CLI for the binary-inclusion encoder challenger.

Smoke: ``--seeds 42 --epochs 1``. Full selection protocol: default seeds and
``--epochs 6``. Training runs only in ``runtimes/gpu/binary_worker.py`` under the
GPU virtualenv; this dispatcher never imports torch. Epoch choice uses inner
rows only; every epoch's inner and outer ``gain``/``prob`` vectors are kept in
the output payload for later nested epoch/policy/blend comparisons.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from reading_priority.goal import binary_encoder, features, policy, protocol  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(prog='goal-binary', description=__doc__)
    parser.add_argument('--name', default='bge-binary',
                        help='candidate name used in the cache path')
    parser.add_argument('--model', default=features.BGE_MODEL,
                        help='BERT/DeBERTa-style encoder with embeddings and encoder.layer')
    parser.add_argument('--revision', default=features.BGE_REVISION,
                        help='pinned revision matching --model')
    parser.add_argument('--seeds', default=None,
                        help='comma separated subset of the fixed split seeds '
                             '(default: every seed of --protocol)')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--lr', type=float, default=3e-5,
                        help='encoder learning rate')
    parser.add_argument('--head-lr', type=float, default=1e-3,
                        help='head learning rate (separate from the encoder)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-length', type=int, default=64)
    parser.add_argument('--freeze', type=int, default=6,
                        help='number of encoder layers frozen below the heads')
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--bce-weight', type=float, default=1.0)
    parser.add_argument('--gain-weight', type=float, default=0.5)
    parser.add_argument('--warmup-fraction', type=float, default=0.1,
                        help='encoder LR warmup fraction; the head LR is constant')
    parser.add_argument('--pooling', choices=['cls-raw', 'cls', 'mean', 'last'],
                        default='cls-raw',
                        help='cls-raw leaves the CLS vector unnormalized')
    parser.add_argument('--gain-head', choices=['ordinal', 'regression'],
                        default='ordinal')
    parser.add_argument('--lora-rank', type=int, default=0,
                        help='positive rank enables local NF4 QLoRA on q_proj/v_proj')
    parser.add_argument('--lora-alpha', type=int, default=16)
    parser.add_argument('--lora-dropout', type=float, default=0.05)
    parser.add_argument('--instruction', default='',
                        help='fixed label-free Instruct/Query prefix for a local encoder')
    parser.add_argument('--normalize-pooling', action='store_true',
                        help='L2-normalize local encoder vectors before supervised heads')
    parser.add_argument('--export-embeddings', action='store_true',
                        help='also cache L2-normalized pooled encoder vectors per epoch')
    parser.add_argument('--seed', type=int, default=20261029)
    parser.add_argument('--inner-size', type=int, default=298)
    parser.add_argument('--protocol', choices=['selection', 'confirmation'],
                        default='selection')
    parser.add_argument('--memory-fraction', type=float, default=0.7,
                        help='per-process GPU memory cap; 0.7 of 8 GiB is 5.6 GiB')
    parser.add_argument('--threads', type=int, choices=[1, 2], default=2,
                        help='CPU threads in the worker (hard cap: 2)')
    parser.add_argument('--blend', type=float, default=0.75,
                        help='reporting policy blend for gain over inclusion')
    parser.add_argument('--fraction', type=float, default=0.66,
                        help='reporting policy top-fraction')
    parser.add_argument('--force', action='store_true',
                        help='ignore valid fold caches and refit')
    parser.add_argument('--out', help='summary JSON path; defaults inside the cache')
    args = parser.parse_args(argv)
    if args.seeds is None:
        seeds = protocol.SEEDS if args.protocol == 'selection' else protocol.CONFIRMATION_SEEDS
    else:
        seeds = tuple(int(piece) for piece in args.seeds.split(',') if piece.strip())
    if not seeds:
        parser.error('--seeds must list at least one split seed')
    chosen = policy.Policy(blend=args.blend, fraction=args.fraction)
    encoder = binary_encoder.BinaryEncoder(
        args.name, model=args.model, revision=args.revision,
        epochs=args.epochs, lr=args.lr, head_lr=args.head_lr,
        batch_size=args.batch_size, max_length=args.max_length,
        freeze_layers=args.freeze, weight_decay=args.weight_decay,
        dropout=args.dropout, bce_weight=args.bce_weight,
        gain_weight=args.gain_weight, warmup_fraction=args.warmup_fraction,
        pooling=args.pooling, gain_head=args.gain_head, seed=args.seed,
        inner_size=args.inner_size, lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        instruction=args.instruction, normalize_pooling=args.normalize_pooling,
        export_embeddings=args.export_embeddings)
    payload, summary_path = binary_encoder.run(
        encoder, seeds=seeds, protocol_name=args.protocol, force=args.force,
        memory_fraction=args.memory_fraction, threads=args.threads,
        chosen=chosen, out=args.out)
    omitted = {'folds', 'inner', 'all_epochs', 'splits', 'rows', 'epochs',
               'fold_digests', 'spec', 'hyper', 'embeddings'}
    print(json.dumps({key: value for key, value in payload.items()
                      if key not in omitted}, indent=1))
    print(f'wrote {summary_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
