"""Fixed-protocol CLI for the compact multiview neural adapter.

The head reads cached BGE, Qwen3-Embedding-0.6B and SPECTER2 title vectors,
trains one CPU torch model per outer fold, and picks each fold's epoch on the
grouped inner holdout only. Per-fold predictions (all inner/outer epochs plus
the picked one) are cached atomically under a source/input/spec digest.

Examples (run from the repository root):

    uv run --frozen python scripts/goal_adapter.py --seeds smoke \\
        --out artifacts/goal/adapter/smoke.json
    uv run --frozen python scripts/goal_adapter.py --seeds full \\
        --out artifacts/goal/adapter/selection.json \\
        --export-predictions artifacts/goal/predictions/adapter.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from reading_priority.goal import metric_adapter, policy  # noqa: E402


def parse_policy(text):
    pieces = dict(piece.split('=', 1) for piece in text.split(',') if piece.strip())
    return policy.Policy(blend=float(pieces.get('blend', 0.75)),
                         fraction=float(pieces.get('fraction', 0.70)),
                         order=pieces.get('order', 'gain'))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='goal_adapter',
        description='Compact multiview residual head on cached title vectors')
    parser.add_argument('--seeds', default='full',
                        help="'full', 'smoke' (first two manifest seeds), or a "
                             'comma-separated seed list')
    parser.add_argument('--protocol', default='selection',
                        choices=('selection', 'confirmation'))
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--dropout', type=float, default=0.30)
    parser.add_argument('--gain-weight', type=float, default=1.0)
    parser.add_argument('--inclusion-weight', type=float, default=1.0)
    parser.add_argument('--label-smoothing', type=float, default=0.02)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--no-linear-skip', action='store_true',
                        help='disable the linear projection residual path')
    parser.add_argument('--model-seed', type=int, default=20261029)
    parser.add_argument('--inner-size', type=int, default=298)
    parser.add_argument('--threads', type=int, default=2,
                        help='CPU intra-op threads (1-4; default 2)')
    parser.add_argument('--epoch-policy', default='blend=0.75,fraction=0.70,order=gain',
                        help='policy used to score inner epochs during selection')
    parser.add_argument('--force', action='store_true',
                        help='ignore existing per-fold caches')
    parser.add_argument('--out', help='summary path (default: cache directory)')
    parser.add_argument('--export-predictions',
                        help='also write goal.py score-predictions-compatible JSON')
    args = parser.parse_args(argv)
    spec = metric_adapter.AdapterSpec(
        hidden=args.hidden, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, weight_decay=args.weight_decay, dropout=args.dropout,
        gain_weight=args.gain_weight, inclusion_weight=args.inclusion_weight,
        label_smoothing=args.label_smoothing, grad_clip=args.grad_clip,
        linear_skip=not args.no_linear_skip, model_seed=args.model_seed,
        inner_size=args.inner_size, threads=args.threads)
    summary, summary_path = metric_adapter.run(
        spec, protocol_name=args.protocol, seeds=args.seeds, force=args.force,
        epoch_policy=parse_policy(args.epoch_policy), out=args.out,
        export_predictions_path=args.export_predictions)
    printable = {key: value for key, value in summary.items() if key != 'rows'}
    printable['summary'] = str(summary_path)
    print(json.dumps(printable, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
