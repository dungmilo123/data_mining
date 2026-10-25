"""Stage dispatcher for the closed inclusion-head experiment."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
import time

from ..data import ROOT
from .config import STAGES, InclusionError, load_config


HANDLERS = {
    'prepare': ('references', 'prepare'),
    'replay-incumbent': ('replay', 'replay_incumbent'),
    'fit-inclusion': ('predictions', 'fit_inclusion'),
    'tune': ('tuning', 'tune'),
    'compare': ('comparison', 'compare'),
    'recommend': ('recommendation', 'recommend'),
    'generate': ('submission', 'generate'),
    'validate-submissions': ('submission', 'validate_submissions'),
    'reproduce': ('reproduce', 'reproduce'),
    'report': ('report', 'report'),
    'verify': ('acceptance', 'verify'),
}


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest='stage', required=True)
    for stage in STAGES:
        command = sub.add_parser(stage)
        command.add_argument('--config', type=Path,
                             default=ROOT / 'experiments/inclusion.json')
        command.add_argument('--run', type=Path, required=True)
        if stage == 'reproduce':
            command.add_argument('--workdir', type=Path, required=True)
    return result


def dispatch(args, config, checksum):
    module, name = HANDLERS[args.stage]
    handler = getattr(importlib.import_module(f'.{module}', __package__), name)
    kwargs = ({'workdir': args.workdir, 'config_path': args.config}
              if args.stage == 'reproduce' else {})
    return handler(config, checksum, args.run, **kwargs)


def main(argv=None):
    args = parser().parse_args(argv)
    started, cpu_started = time.perf_counter(), time.process_time()
    checksum, error, code = None, '', 0
    try:
        config, checksum = load_config(args.config)
        if args.stage in ('tune', 'compare', 'recommend', 'validate-submissions', 'report'):
            from .guards import cache_only
            with cache_only():
                dispatch(args, config, checksum)
        else:
            dispatch(args, config, checksum)
    except (InclusionError, OSError, ValueError) as exc:
        error, code = str(exc), 1
        print(f'error: {error}', file=sys.stderr)
    if (args.run / 'protocol.json').is_file():
        from .receipts import record
        try:
            record(args.run, args.stage,
                   sys.argv if argv is None else ['scripts/inclusion.py', *argv],
                   code, started, cpu_started, checksum, error)
        except (OSError, InclusionError) as exc:
            print(f'error: command receipt publication failed: {exc}', file=sys.stderr)
            return 1
    if not code:
        print(f'{args.stage}: {args.run}')
    return code
