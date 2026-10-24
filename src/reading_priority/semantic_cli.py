"""Separate development-only semantic dispatcher; no final or submission mode."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .data import ROOT
from .semantic import (SemanticError, load_config, load_execution_context,
                       load_protocol, prepare_references, read_json, run_semantic)
from .semantic_io import check_destination, write_json, write_markdown

DEFAULT_CONFIG = ROOT / 'experiments/semantic.json'


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    descriptions = {
        'prepare': 'register and replay immutable historical references',
        'acquire-models': 'explicitly restore pinned model assets (network stage)',
        'encode': 'offline development-title extraction into validated shards',
        'run': 'nested development comparison using cached vectors only',
        'summarize': 'render frozen comparisons without fitting',
        'analyze-errors': 'diagnose frozen development outputs without tuning',
        'verify': 'validate acceptance evidence and completeness',
    }
    for command, description in descriptions.items():
        p = sub.add_parser(command, help=description)
        p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
        p.add_argument('--out', type=Path, required=True)
        if command == 'acquire-models':
            p.add_argument('--model-dir', type=Path, required=True)
        elif command == 'encode':
            p.add_argument('--models', type=Path, required=True)
        elif command == 'run':
            p.add_argument('--references', type=Path, required=True)
            p.add_argument('--embeddings', type=Path, required=True)
            p.add_argument('--cache', type=Path, required=True)
        elif command in ('summarize', 'analyze-errors', 'verify'):
            p.add_argument('--results', type=Path, required=True)
        if command in ('encode', 'run'):
            mode = p.add_mutually_exclusive_group()
            mode.add_argument('--resume', action='store_true', default=True,
                              help='reuse complete compatible units (default)')
            mode.add_argument('--fresh', action='store_true',
                              help='require a new destination for fresh computation')
        if command == 'summarize':
            p.add_argument('--json-out', type=Path, required=True)
            p.add_argument('--recommendation-out', type=Path, required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        config, checksum = load_config(args.config)
        return _dispatch(args, config, checksum)
    except (SemanticError, ValueError, OSError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


def _dispatch(args, config, checksum):
    if args.command == 'prepare':
        check_destination(args.out, [args.config])
        if args.out.exists():
            raise SemanticError('prepare requires a new reference destination')
        document = prepare_references(config, checksum)
        write_json(args.out, document, [args.config])
        print(f'prepare: wrote {args.out}')
        return 0
    if args.command == 'acquire-models':
        from .embeddings import acquire_models
        check_destination(args.out, [args.config, args.model_dir])
        check_destination(args.model_dir, [args.config, args.out])
        acquire_models(config, args.model_dir, args.out)
        print(f'acquire-models: wrote {args.out}')
        return 0
    if args.command == 'encode':
        from .embeddings import encode_development
        models = read_json(args.models)
        protected = [args.config, args.models, models['model_dir']]
        check_destination(args.out, protected)
        _, counts = encode_development(config, checksum, models, args.out,
                                       fresh=args.fresh, protected=protected)
        print(f'encode: wrote/verified {args.out}: {counts}')
        return 0
    if args.command == 'run':
        protected = [args.config, args.references, args.embeddings, args.embeddings.parent]
        controls = args.out.parent / 'representation-controls.json'
        resources = args.out.parent / 'resources.json'
        outputs = [args.out, controls, resources]
        if len({p.resolve() for p in outputs}) != len(outputs):
            raise SemanticError('run outputs and sidecars must have distinct destinations')
        for path in outputs:
            check_destination(path, [*protected, args.cache, *(p for p in outputs if p != path)])
        check_destination(args.cache / 'identity.json', [*protected, *outputs])
        context, store, references = load_execution_context(config, checksum, args.references, args.embeddings)
        results = run_semantic(context, store, references, config, checksum, args.cache,
                               protected=[*protected, *outputs], fresh=args.fresh,
                               progress=lambda message: print(message, file=sys.stderr))
        write_json(controls, {'schema_version': 1, 'controls': results['controls']}, [*protected, args.out, resources])
        write_json(resources, results['runtime'], [*protected, args.out, controls])
        results['sidecars'] = {'controls': str(controls), 'resources': str(resources)}
        from .data import sha256
        results['input_artifacts'] = {name: {'path': str(path), 'sha256': sha256(path)}
                                      for name, path in (('config', args.config),
                                                         ('references', args.references),
                                                         ('embeddings', args.embeddings))}
        write_json(args.out, results, [*protected, controls, resources])
        print(f'run: wrote {args.out}')
        return 0
    if args.command == 'summarize':
        from .semantic_reporting import build_comparison, build_recommendation, render_markdown
        outputs = [args.out, args.json_out, args.recommendation_out]
        protected = [args.config, args.results]
        if len({p.resolve() for p in outputs}) != len(outputs):
            raise SemanticError('summary outputs must have distinct destinations')
        for path in outputs:
            check_destination(path, [*protected, *(p for p in outputs if p != path)])
        results = read_json(args.results)
        comparison = build_comparison(results, config, load_protocol(config))
        recommendation = build_recommendation(comparison, results, config)
        write_markdown(args.out, render_markdown(comparison, recommendation),
                       [*protected, args.json_out, args.recommendation_out])
        write_json(args.json_out, comparison, [*protected, args.out, args.recommendation_out])
        write_json(args.recommendation_out, recommendation, [*protected, args.out, args.json_out])
        print(f'summarize: wrote {args.out}')
        return 0
    if args.command == 'analyze-errors':
        from .semantic_reporting import analyze_errors
        protected = [args.config, args.results]
        check_destination(args.out, protected)
        results = read_json(args.results)
        document = analyze_errors(results, config, load_protocol(config))
        write_json(args.out, document, protected)
        print(f'analyze-errors: wrote {args.out}')
        return 0
    if args.command == 'verify':
        from .semantic_reporting import verify_acceptance
        protected = [args.config, args.results, args.results.parent / 'execution-evidence.json']
        protected += [args.results.parent / name for name in (
            'models.json', 'comparison.json', 'comparison.md', 'recommendation.json',
            'errors.json', 'resources.json', 'representation-controls.json')]
        check_destination(args.out, protected)
        results = read_json(args.results)
        for name, entry in results.get('input_artifacts', {}).items():
            path = Path(entry['path'])
            path = path if path.is_absolute() else ROOT / path
            protected.append(path)
            if name == 'embeddings':
                protected.append(path.parent)
        models_path = args.results.parent / 'models.json'
        if models_path.is_file():
            protected.append(Path(read_json(models_path)['model_dir']))
        evidence_path = args.results.parent / 'execution-evidence.json'
        if evidence_path.is_file():
            evidence = read_json(evidence_path)
            protected.extend(Path(c['log_path']) for c in evidence.get('commands', []))
            protected.extend(Path(c['proof_path']) for c in evidence.get('checks', {}).values())
        check_destination(args.out, protected)
        document = verify_acceptance(results, config, load_protocol(config), args.results.parent)
        write_json(args.out, document, protected)
        print(f'verify: complete={document["complete"]}; wrote {args.out}')
        return 0 if document['complete'] else 1
    # Commands are enabled as their implementation and boundary checks land.
    raise SemanticError(f'{args.command}: implementation is not available yet')


if __name__ == '__main__':
    raise SystemExit(main())
