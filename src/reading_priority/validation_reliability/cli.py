"""Closed stage dispatch with separate partition and scientific namespaces."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from threadpoolctl import threadpool_limits

from ..data import ROOT
from .config import STAGES, load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments/reliability.json')
    parser.add_argument('--run', type=Path, default=ROOT / 'artifacts/change11/main-v1')
    parser.add_argument('--partitions', type=Path, default=ROOT / 'artifacts/change11/partitions-v1')
    parser.add_argument('--workdir', type=Path)
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args(argv)
    config, checksum = load_config(args.config)
    from .workflow import dispatch
    with threadpool_limits(limits=config['threads']):
        result = dispatch(args, config, checksum)
    from .io import emit
    receipts = args.run / 'execution'
    sequence = len(list(receipts.glob('*.json')))
    emit(receipts / f'{sequence:03d}-{args.stage}.json', {
        'argv': [sys.executable, str(Path(__file__).resolve().parents[3] / 'scripts/reliability.py'),
                 *(sys.argv[1:] if argv is None else argv)],
        'cwd': str(Path.cwd()), 'exit_code': 0, 'result': result}, args.run)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0
