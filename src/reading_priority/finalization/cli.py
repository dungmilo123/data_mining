"""Change 07 finalization dispatcher."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import time

from ..data import ROOT
from .acceptance import verify_run
from .comparison import compare, prepare
from .config import FinalizationError, load_config
from .confirmation import evaluate_final
from .decision import decide
from .io import append_evidence, command_receipt, read_json
from .report import report
from .reproduce import reproduce
from .submission import generate, validate_submission


DEFAULT_CONFIG = ROOT / 'experiments/finalization.json'


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command, description in {
        'prepare': 'register accepted references and the closed candidate registry',
        'compare': 'evaluate only the four frozen deployment tuples',
        'decide': 'seal the D4 primary/fallback decision and D6 thresholds',
        'evaluate-final': 'run the single confirmatory event for the sealed pair',
        'generate': 'fit the selected candidate on all training rows and write the CSV',
        'validate-submission': 'independently reload and validate the written CSV',
        'reproduce': 'fresh-source, fresh-locked-environment reproduction',
        'verify': 'aggregate receipts and acceptance checks',
        'report': 'render the receipt-only review package',
    }.items():
        p = sub.add_parser(command, help=description)
        p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
        if command in ('prepare', 'compare', 'decide', 'evaluate-final',
                       'reproduce', 'verify', 'report'):
            p.add_argument('--run', type=Path, required=True)
        if command == 'generate':
            p.add_argument('--decision', type=Path, required=True)
            p.add_argument('--final-receipt', type=Path, required=True)
            p.add_argument('--out', type=Path, required=True)
        if command == 'validate-submission':
            p.add_argument('--bundle', type=Path, required=True)
        if command == 'reproduce':
            p.add_argument('--workdir', type=Path, required=True)
    return parser


def _run_directory(args):
    if args.command in ('prepare', 'compare', 'decide', 'evaluate-final',
                        'reproduce', 'verify', 'report'):
        return args.run
    if args.command == 'generate':
        return args.decision.parent
    if args.command == 'validate-submission':
        return args.bundle.parent
    return None


def _outputs(args, run):
    if args.command == 'validate-submission':
        return [args.bundle / 'validation.json', args.bundle / 'submission.csv']
    if args.command == 'generate':
        return [args.out / 'submission.csv', args.out / 'validation.json',
                args.out / 'provenance.json']
    names = {
        'prepare': ['references.json', 'preservation.json', 'candidates.json'],
        'compare': ['development/results.json', 'comparison.json',
                    'comparison.md', 'errors.json', 'resources.json'],
        'decide': ['pre-final-checks.json', 'decision.json', 'decision-seal.json',
                   'decision.md'],
        'evaluate-final': ['final/predictions.json', 'final/evaluation.json',
                           'final/audit.json', 'final/receipt.json'],
        'reproduce': ['clean-reproduction.json'],
        'verify': ['acceptance.json'],
        'report': ['report.md', 'report.json'],
    }[args.command]
    return [run / name for name in names]


def _dispatch(args, config, checksum):
    if args.command == 'prepare':
        if args.run.exists() and any(args.run.iterdir()):
            if not (args.run / 'references.json').is_file():
                raise FinalizationError('prepare requires a fresh or prepared namespace')
        prepare(config, checksum, args.run)
        return 0, f'prepare: wrote {args.run}'
    if args.command == 'compare':
        comparison = compare(config, checksum, args.run)
        return 0, (f"compare: four frozen candidates; fits="
                   f"{comparison['resources']['fit_count']}")
    if args.command == 'decide':
        document, seal = decide(config, checksum, args.run)
        return 0, (f"decide: primary={document['decision']['primary']} "
                   f"fallback={document['decision']['fallback']} "
                   f"seal={seal['scientific_payload_fingerprint']}")
    if args.command == 'evaluate-final':
        result = evaluate_final(config, checksum, args.run)
        if result['reused']:
            return 0, f"evaluate-final: existing completed consumption reused"
        return 0, (f"evaluate-final: audit passed; receipt="
                   f"{result['receipt_path']}")
    if args.command == 'generate':
        result = generate(config, checksum, args.decision, args.final_receipt,
                          args.out)
        return 0, (f"generate: {result['validation']['selected']}/596 selected; "
                   f"csv={result['csv_sha256']}")
    if args.command == 'validate-submission':
        configuration = read_json(args.bundle / 'configuration.json')
        result = validate_submission(config, args.bundle,
                                     expected_candidate=configuration['candidate'])
        if not result['passed']:
            raise FinalizationError('independent submission validation failed')
        return 0, (f"validate-submission: passed; csv={result['csv_sha256']}")
    if args.command == 'reproduce':
        document = reproduce(config, args.run, args.workdir)
        return 0, (f"reproduce: passed={document['passed']}; "
                   f"csv={document['clean_csv_sha256']}")
    if args.command == 'verify':
        document = verify_run(config, checksum, args.run)
        if not document['complete']:
            return 1, f"verify: incomplete; checks={document['checks']}"
        return 0, 'verify: complete acceptance'
    if args.command == 'report':
        acceptance, text = report(config, args.run)
        return 0, (f"report: {acceptance['complete']}; "
                   f"wrote {args.run / 'report.md'}")
    raise FinalizationError(f'unknown command {args.command!r}')


def main(argv=None):
    args = _parser().parse_args(argv)
    started, cpu_started = time.perf_counter(), time.process_time()
    stdout, stderr = io.StringIO(), io.StringIO()
    code, summary = 1, ''
    try:
        config, checksum = load_config(args.config)
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code, summary = _dispatch(args, config, checksum)
        print(summary)
    except (FinalizationError, ValueError, OSError, KeyError) as exc:
        stderr.write(f'error: {exc}\n')
        print(f'error: {exc}', file=sys.stderr)
        code = 1
    run = _run_directory(args)
    if run is not None:
        try:
            config_for_receipt = config if 'config' in locals() else None
            receipt = command_receipt(
                args.command, sys.argv if argv is None else ['finalize.py', *argv],
                Path.cwd(), code, stdout.getvalue(), stderr.getvalue(),
                inputs=[args.config, ROOT / 'datasets/train.csv',
                        ROOT / 'datasets/test_formatted.csv'],
                outputs=[path for path in _outputs(args, run) if path.is_file()],
                seeds=None if config_for_receipt is None else config_for_receipt['seeds'],
                started=started,
                cpu_seconds=time.process_time() - cpu_started,
                scope='CLI process; volatile counters excluded from scientific identities')
            receipt['seeds'] = None if config_for_receipt is None else config_for_receipt['seeds']
            append_evidence(run, receipt, config_for_receipt)
        except (OSError, FinalizationError) as exc:
            print(f'warning: could not record receipt: {exc}', file=sys.stderr)
    return code
