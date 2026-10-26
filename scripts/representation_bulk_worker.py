#!/usr/bin/env python3
"""Label-free, local-only development extraction; no supervised dependencies."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[name] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from reading_priority.data import sha256
from reading_priority.representation_inclusion.cache import verify_source
from reading_priority.representation_inclusion.config import RepresentationError, read_json
from reading_priority.representation_inclusion.encoders import load_encoder
from reading_priority.representation_inclusion.exchange import validate_request
from reading_priority.representation_inclusion.io import publish, write_json
from reading_priority.representation_inclusion.protocol import seal, verify_seal
from reading_priority.representation_inclusion.vectors import load_shard, shard_bytes, shard_metadata, validate_vectors
from reading_priority.splits import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('request', 'material', 'result', 'run'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    request = validate_request(read_json(args.request))
    material = read_json(args.material)
    dep = request['dependencies']
    protocol = read_json(dep['execution_protocol_path'])
    verify_seal(protocol)
    verify_source(protocol['source'])
    if (dep['operation'] != 'development-bulk' or protocol['identity'] != dep['execution_protocol_identity']
            or material['protocol_identity'] != protocol['identity']
            or fingerprint(material) != dep['material_identity']
            or request['rows'] != protocol['rows'] or material['rows'] != protocol['rows']
            or request['population_identity'] != protocol['population_identity']
            or request['candidate'] != material['candidate']
            or material['phase'] != 'development' or len(request['rows']) != 2196
            or protocol['scientific_protocol'].get('preflight_checks_passed') is not True):
        raise RepresentationError('bulk worker population/phase/protocol/material mismatch')
    run, candidate = Path(args.run), request['candidate']
    directory = run / f'embeddings/{candidate}'
    fresh = reused = 0
    reports = []
    encoder = None
    started, cpu = time.perf_counter(), time.process_time()
    for start in range(0, 2196, 128):
        stop = min(start + 128, 2196)
        metadata = shard_metadata(material, start, stop)
        path = directory / f'shard-{start:05d}-{stop:05d}.npz'
        if path.exists():
            load_shard(path, metadata)
            reused += 1
        else:
            if encoder is None:
                encoder = load_encoder(candidate, ROOT / protocol['models_path'])
            matrix, report = encoder.encode(request['rows'][start:stop])
            validate_vectors(matrix, [r['id'] for r in metadata['rows']], candidate)
            publish(path, shard_bytes(matrix, metadata), run)
            reports.append(report)
            fresh += 1
        if dep['stop_after'] is not None and fresh >= dep['stop_after']:
            break
    write_json(args.result, seal({'passed': True, 'request_identity': request['identity'],
                                 'material_identity': fingerprint(material),
                                 'candidate': candidate, 'fresh_shards': fresh, 'reused_shards': reused,
                                 'reports': reports, 'wall_seconds': time.perf_counter() - started,
                                 'cpu_seconds': time.process_time() - cpu,
                                 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}), run)


if __name__ == '__main__':
    def prohibited(*args, **kwargs):
        raise RepresentationError('bulk local-only worker attempted network access')
    with ExitStack() as stack:
        for target in ('socket.socket', 'socket.create_connection', 'socket.getaddrinfo'):
            stack.enter_context(patch(target, side_effect=prohibited))
        main()
