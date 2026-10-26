"""Explicit Change 10 stage commands."""
import argparse
import json
from importlib import import_module
from importlib.util import find_spec

from .config import load_config
from .references import verify_references
from .protocol import prepare
from .io import read_json, verify_inventory, write_json
from ..splits import fingerprint


def main(argv=None):
    later = {'diagnose': 'diagnostics', 'qualify': 'qualification',
             'generate': 'deployment', 'validate-submission': 'submission',
             'reproduce': 'reproduce', 'verify': 'acceptance', 'report': 'report'}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'prepare-retry', 'replay-incumbent', 'restore-runtime', 'acquire-models', 'preflight', 'prepare-development', 'encode', 'fit-inclusion', 'choose', 'compare', 'authorize', 'reproduce-deployment', 'report-deployment', *later))
    parser.add_argument('--config', default='experiments/representations.json')
    parser.add_argument('--run')
    parser.add_argument('--models')
    parser.add_argument('--preflight')
    parser.add_argument('--candidate', choices=('B', 'C', 'D'))
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--workdir')
    parser.add_argument('--authorization')
    parser.add_argument('--scientific-run')
    parser.add_argument('--bundle')
    parser.add_argument('--instruction')
    parser.add_argument('--out')
    args = parser.parse_args(argv)
    config, checksum = load_config(args.config)
    if args.stage == 'authorize':
        from .deployment import create_authorization
        if not args.scientific_run or not args.instruction or not args.out:
            parser.error('authorize requires --scientific-run, --instruction and --out')
        document = create_authorization(args.scientific_run, args.instruction, args.out)
        print(json.dumps({'authorization_identity': document['identity'],
                          'candidate': document['procedure']['candidate'],
                          'out': args.out}, indent=2))
        return 0
    if args.stage == 'reproduce-deployment':
        from .deployment_reproduce import reproduce_deployment
        if not args.run or not args.workdir:
            parser.error('reproduce-deployment requires --run and --workdir')
        document = reproduce_deployment(args.run, args.workdir)
        print(json.dumps({'passed': document['passed'], 'csv_sha256': document['csv_sha256'],
                          'new_storage_bytes': document['new_storage_bytes'],
                          'identity': document['identity']}, indent=2))
        return 0
    if args.stage == 'report-deployment':
        from .deployment_report import build
        if not args.run:
            parser.error('report-deployment requires --run')
        acceptance = build(args.run)
        print(json.dumps({'passed': acceptance['passed'], 'state': acceptance['state'],
                          'csv_path': acceptance['csv_path'],
                          'csv_sha256': acceptance['csv_sha256'],
                          'identity': acceptance['identity']}, indent=2))
        return 0
    if args.stage in later:
        module = __package__ + '.' + later[args.stage]
        if find_spec(module) is None:
            parser.error('this later stage awaits implementation; no execution is permitted yet')
        return import_module(module).main(args)
    if args.stage == 'compare':
        from .comparison import compare
        if not args.run:
            parser.error('compare requires --run')
        comparison = compare(args.run)
        print(json.dumps({name: {g: data['metrics']['score']['mean'] for g, data in summary.items()}
                          for name, summary in comparison['summaries'].items()}, indent=2))
        return 0
    if args.stage == 'choose':
        from .selection import choose
        if not args.run:
            parser.error('choose requires --run')
        choices = choose(args.run)
        print(json.dumps({'outer_winners': choices['outer_winners'],
                          'deployment_preference': choices['deployment_preference']}, indent=2))
        return 0
    if args.stage == 'fit-inclusion':
        from .predictions import fit_inclusion
        if not args.run:
            parser.error('fit-inclusion requires --run')
        result = fit_inclusion(args.run, stop_after=args.stop_after)
        print(json.dumps({'state': result.get('state', 'predictions-complete'),
                          'units': len(result['units']), 'identity': result.get('identity')}, indent=2))
        return 0
    if args.stage == 'prepare-development':
        from .development import prepare_development
        if not args.run or not args.models or not args.preflight:
            parser.error('prepare-development requires --run, --models and --preflight')
        protocol = prepare_development(config, args.run, args.preflight, args.models)
        print(json.dumps({'state': protocol['state'], 'identity': protocol['identity']}, indent=2))
        return 0
    if args.stage == 'encode':
        from .development import encode_candidate
        if not args.run or not args.candidate:
            parser.error('encode requires --run and --candidate')
        if args.stop_after is not None and args.stop_after <= 0:
            parser.error('--stop-after must be positive')
        result = encode_candidate(args.run, args.candidate, stop_after=args.stop_after)
        print(json.dumps({'candidate': args.candidate,
                          'state': result.get('state', 'worker-interrupted-after-complete-shard'),
                          'identity': result.get('content_identity', result.get('identity'))}, indent=2))
        return 0
    if args.stage == 'prepare-retry':
        from .retry import prepare_retry
        if not args.run:
            parser.error('prepare-retry requires --run')
        plan = prepare_retry(config, checksum, args.run)
        print(json.dumps({'state': plan['state'], 'identity': plan['identity'],
                          'corrective_retry_identity': plan['corrective_retry']['identity']}, indent=2))
        return 0
    if args.stage == 'preflight':
        from .preflight import smoke
        if not args.run or not args.models:
            parser.error('preflight requires --run and --models')
        protocol = smoke(config, args.run, args.models)
        print(json.dumps({'identity': protocol['identity'], 'resources': protocol['resources']}, indent=2))
        return 0
    if args.stage == 'acquire-models':
        from .assets import acquire_models
        if not args.run:
            parser.error('acquire-models requires --run')
        models = acquire_models(args.run)
        print(json.dumps({'identity': models['identity'],
                          'total_model_bytes': models['total_model_bytes']}, indent=2))
        return 0
    if args.stage == 'restore-runtime':
        from .runtime import restore_and_probe
        if not args.run:
            parser.error('restore-runtime requires --run')
        receipt = restore_and_probe(args.run)
        print(json.dumps(receipt, indent=2))
        return 0
    if args.stage == 'prepare':
        if not args.run:
            parser.error('prepare requires --run')
        plan = prepare(config, checksum, args.run)
        print(json.dumps({'state': plan['state'], 'identity': plan['identity']}, indent=2))
        return 0
    _, _, receipt = verify_references()
    if args.run:
        from pathlib import Path
        run = Path(args.run)
        if fingerprint(read_json(run / 'references.json')) != fingerprint(receipt):
            raise ValueError('baseline references changed since prepare')
        verify_inventory(read_json(run / 'preservation.json'))
        write_json(run / 'incumbent-replay.json', receipt, run)
    print(json.dumps({'passed': receipt['passed'], 'identity': receipt['identity'],
                      'development_units': len(receipt['units']),
                      'csv_sha256': receipt['submission_replay']['csv_sha256'],
                      'model_fits': 0, 'encodes': 0, 'new_final_evaluations': 0}, indent=2))
    return 0
