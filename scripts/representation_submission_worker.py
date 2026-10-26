#!/usr/bin/env python3
"""Native selected-encoder extraction under explicit representation authority."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from unittest.mock import patch

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[name] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from reading_priority.representation_inclusion.cache import verify_source
from reading_priority.representation_inclusion.config import REGISTRY, RepresentationError, profiles, read_json
from reading_priority.representation_inclusion.encoders import load_encoder
from reading_priority.representation_inclusion.io import publish
from reading_priority.representation_inclusion.protocol import verify_seal
from reading_priority.representation_inclusion.vectors import shard_bytes, shard_metadata, validate_vectors
from reading_priority.splits import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    request = read_json(args.request)
    verify_seal(request)
    authority, material, procedure = request['authorization'], request['material'], request['procedure']
    verify_seal(authority)
    recorded = read_json(Path(args.run) / 'authorization.json')
    if (authority != recorded or authority.get('kind') != 'explicit-human-representation-publication'
            or authority.get('scope') != 'changed-representation' or authority.get('human_authorized') is not True
            or authority['procedure'] != procedure or material['authorization_identity'] != authority['identity']
            or material['phase'] != 'submission' or material['procedure_identity'] != fingerprint(procedure)):
        raise RepresentationError('submission worker lacks matching explicit representation authority')
    candidate = procedure['candidate']
    if (candidate not in 'BCD' or material['registry'] != REGISTRY[candidate]
            or material['profile'] != profiles()[candidate] or material['candidate'] != candidate
            or len(material['train_ids']) != 2494 or len(material['test_ids']) != 596
            or set(material['train_ids']) & set(material['test_ids'])
            or len(material['rows']) != 3090
            or {r['id'] for r in material['rows']} != set(material['train_ids']) | set(material['test_ids'])):
        raise RepresentationError('authorized submission model/profile/population mismatch')
    verify_source(material['source'])
    encoder = load_encoder(candidate, ROOT / request['models_path'])
    if encoder.assets_identity != material['models_identity']:
        raise RepresentationError('authorized model asset identity drift')
    for start in range(0, 3090, 128):
        stop = min(start + 128, 3090)
        rows = material['rows'][start:stop]
        matrix, _ = encoder.encode(rows)
        validate_vectors(matrix, [r['id'] for r in rows], candidate)
        path = Path(args.run) / f'submission-vectors/shard-{start:05d}-{stop:05d}.npz'
        publish(path, shard_bytes(matrix, shard_metadata(material, start, stop)), args.run)


if __name__ == '__main__':
    def prohibited(*args, **kwargs):
        raise RepresentationError('authorized extraction attempted network access')
    with ExitStack() as stack:
        for target in ('socket.socket', 'socket.create_connection', 'socket.getaddrinfo'):
            stack.enter_context(patch(target, side_effect=prohibited))
        main()
