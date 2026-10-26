#!/usr/bin/env python3
"""Execute and retain the actual Change 10 acceptance check commands."""
import argparse
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[name] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from reading_priority.representation_inclusion.acceptance import checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('checks',))
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    checks(args.run)
