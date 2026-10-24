#!/usr/bin/env python3
"""Change 03 entry point: canonical one-thread CPU profile before imports."""
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLAS_NUM_THREADS',
             'OMP_THREAD_LIMIT'):
    os.environ[name] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reading_priority.semantic_cli import main

if __name__ == '__main__':
    raise SystemExit(main())
