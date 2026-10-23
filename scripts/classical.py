#!/usr/bin/env python3
"""Classical Change 02 entry point; thread env must be set before NumPy import."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def _apply_thread_environment():
    argv = sys.argv[1:]
    config_path = ROOT / 'experiments/classical.json'
    if '--config' in argv:
        index = argv.index('--config')
        if index + 1 < len(argv):
            candidate = Path(argv[index + 1])
            config_path = candidate if candidate.is_absolute() else Path.cwd() / candidate
    try:
        config = json.loads(config_path.read_text(encoding='utf-8'))
        threads = config['threads']
        numeric = str(int(threads['numeric']))
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            os.environ[name] = numeric
        os.environ['BLAS_NUM_THREADS'] = str(int(threads['blas']))
        os.environ['OMP_THREAD_LIMIT'] = str(int(threads['openmp']))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        # The dispatcher reports malformed/missing configuration with a clear error.
        pass


_apply_thread_environment()
sys.path.insert(0, str(ROOT / 'src'))
from reading_priority.classical_cli import main

if __name__ == '__main__':
    raise SystemExit(main())
