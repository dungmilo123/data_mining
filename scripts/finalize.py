#!/usr/bin/env python3
"""Change 07 entry point with the canonical one-thread numerical profile."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def _thread_environment():
    config_path = ROOT / 'experiments/finalization.json'
    argv = sys.argv[1:]
    if '--config' in argv:
        index = argv.index('--config')
        if index + 1 < len(argv):
            candidate = Path(argv[index + 1])
            config_path = candidate if candidate.is_absolute() else Path.cwd() / candidate
    try:
        seeds = json.loads(config_path.read_text(encoding='utf-8'))['seeds']
        numeric = str(int(seeds['numeric_threads']))
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            os.environ[name] = numeric
        os.environ['BLAS_NUM_THREADS'] = str(int(seeds['blas_threads']))
        os.environ['OMP_THREAD_LIMIT'] = str(int(seeds['openmp_threads']))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        pass
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'


_thread_environment()
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
from reading_priority.finalization.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
