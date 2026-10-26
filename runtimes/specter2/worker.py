"""Isolated SPECTER2 worker; input/output is immutable manifested data."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[name] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

from reading_priority.data import sha256
from reading_priority.representation_inclusion.config import RepresentationError, read_json
from reading_priority.representation_inclusion.exchange import runtime_receipt, validate_request
from reading_priority.representation_inclusion.io import write_json
from reading_priority.representation_inclusion.protocol import seal
from reading_priority.splits import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    document = validate_request(read_json(args.request))
    if document['candidate'] not in ('B', 'C'):
        raise RepresentationError('SPECTER2 worker accepts only B/C')
    if document['dependencies']['worker_lock_sha256'] != sha256(Path(__file__).with_name('uv.lock')):
        raise RepresentationError('isolated worker lock drift')
    if document['dependencies']['worker_source_sha256'] != sha256(Path(__file__)):
        raise RepresentationError('isolated worker source drift')
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer
    import torch
    runtime = runtime_receipt()
    if (runtime['packages'].get('adapters') != '1.3.0'
            or runtime['packages'].get('transformers') != '4.57.6'
            or not callable(AutoAdapterModel.from_pretrained)
            or not callable(AutoTokenizer.from_pretrained)):
        raise RepresentationError('isolated released runtime import/version mismatch')
    if document['action'] != 'probe':
        from reading_priority.representation_inclusion.worker import execute_smoke
        execute_smoke(document, args.run, args.result)
        return
    result = seal({'schema_version': 1, 'passed': True, 'candidate': document['candidate'],
                   'request_identity': document['identity'],
                   'dependencies': document['dependencies'], 'ids': [],
                   'input_sha256': fingerprint(document['rows']), 'runtime': runtime,
                   'cpu_only': torch.version.cuda is None, 'encodes': 0})
    write_json(args.result, result, args.run)


if __name__ == '__main__':
    main()
