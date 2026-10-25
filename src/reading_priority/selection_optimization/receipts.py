"""Immutable receipts for actually executed Change 08 commands."""
from __future__ import annotations

from pathlib import Path
import resource
import time

from ..data import INPUTS, ROOT, sha256
from .io import source_identity, write_json


def record(run, stage, argv, exit_code, started, cpu_started, checksum, error=''):
    run = Path(run)
    receipt = {'stage': stage, 'argv': list(map(str, argv)), 'cwd': str(Path.cwd()),
               'exit_code': exit_code, 'error': error, 'source': source_identity(),
               'configuration_checksum': checksum,
               'input_checksums': {name: sha256(path) for name, path in INPUTS.items()},
               'protocol_sha256': sha256(run / 'protocol.json') if (run / 'protocol.json').is_file() else None,
               'resources': {'wall_seconds': time.perf_counter() - started,
                             'cpu_seconds': time.process_time() - cpu_started,
                             'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
               'new_final_evaluations': 0}
    receipt['cache_only_guards'] = stage in ('tune', 'compare', 'recommend', 'validate-submissions', 'report')
    path = run / f'execution/{time.time_ns()}-{stage}.json'
    write_json(path, receipt, run)
    return receipt
