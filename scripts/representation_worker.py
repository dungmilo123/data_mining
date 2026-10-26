#!/usr/bin/env python3
"""CPU-only Qwen worker in the accepted main runtime."""
import argparse
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[name] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from reading_priority.representation_inclusion.config import RepresentationError, read_json
from reading_priority.representation_inclusion.worker import execute_smoke


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    document = read_json(args.request)
    if document['candidate'] != 'D':
        raise RepresentationError('main worker is restricted to D')
    execute_smoke(document, args.run, args.result)
