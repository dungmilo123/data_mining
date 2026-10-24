"""Development-only Change 04 dispatcher; no final/test/submission mode."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from ..data import ROOT
from ..semantic import load_config as load_semantic_config, load_protocol, read_json
from .config import (EnsembleError, check_reference, check_reference as config_reference,
                     load_config)
from .io import check_destination, write_json, write_markdown
from .protocol import load_embedding_store, prepare_references

DEFAULT_CONFIG = ROOT / 'experiments/ensemble.json'


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    descriptions = {
        'prepare': 'replay original manifests and register immutable references',
        'verify-equivalence': 'compare source-style and production behavior',
        'run': 'execute six fixed configurations on ten outer partitions',
        'summarize': 'render paired comparisons without fitting',
        'analyze-errors': 'analyze frozen errors and ordering without tuning',
        'audit': 'build the classified replication audit',
        'verify': 'validate acceptance evidence and completeness',
    }
    for command, description in descriptions.items():
        p = sub.add_parser(command, help=description)
        p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
        p.add_argument('--out', type=Path, required=True)
        if command == 'run':
            p.add_argument('--references', type=Path, required=True)
            p.add_argument('--embeddings', type=Path, required=True)
            p.add_argument('--cache', type=Path, required=True)
            mode = p.add_mutually_exclusive_group()
            mode.add_argument('--resume', action='store_true', default=True,
                              help='reuse complete compatible units (default)')
            mode.add_argument('--fresh', action='store_true',
                              help='require a new destination for fresh computation')
        elif command in ('summarize', 'analyze-errors', 'verify'):
            p.add_argument('--results', type=Path, required=True)
        if command == 'summarize':
            p.add_argument('--json-out', type=Path, required=True)
            p.add_argument('--recommendation-out', type=Path, required=True)
        if command == 'audit':
            p.add_argument('--equivalence', type=Path, required=True)
            p.add_argument('--results', type=Path, required=True)
            p.add_argument('--markdown-out', type=Path, required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        config, checksum = load_config(args.config)
        return _dispatch(args, config, checksum)
    except (EnsembleError, ValueError, OSError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


def _dispatch(args, config, checksum):
    if args.command == 'prepare':
        check_destination(args.out, config, [args.config])
        if args.out.exists():
            raise EnsembleError('prepare requires a new reference destination')
        document = prepare_references(config, checksum)
        write_json(args.out, document, config, [args.config])
        print(f'prepare: wrote {args.out}')
        return 0
    if args.command == 'verify-equivalence':
        from .verification import verify_equivalence
        check_destination(args.out, config, [args.config])
        semantic_config, _ = load_semantic_config(
            config_reference(config['references']['semantic_config'], 'semantic_config'))
        context = load_protocol(semantic_config)
        store, _, _, _, _ = load_embedding_store(
            config, checksum, context, verify_models=False)
        document = verify_equivalence(config, context, store)
        document['configuration_checksum'] = checksum
        document['embedding_identity'] = store.identity
        write_json(args.out, document, config, [args.config])
        print(f'verify-equivalence: passed={document["passed"]}; wrote {args.out}')
        return 0 if document['passed'] else 1
    if args.command == 'run':
        from .runner import guarded_run
        check_destination(args.out, config, [args.config, args.references])
        check_destination(args.cache / 'identity.json', config,
                          [args.config, args.references, args.out])
        results = guarded_run(config, checksum, args.references, args.cache,
                              args.out, protected=[args.config, args.references,
                                                   args.out], fresh=args.fresh,
                              progress=lambda message: print(message, file=sys.stderr))
        results['input_artifacts'] = {
            name: {'path': str(path), 'sha256': __import__('reading_priority.data',
                                                           fromlist=['sha256']).sha256(path)}
            for name, path in (('config', args.config),
                               ('references', args.references),
                               ('embeddings', args.embeddings))}
        write_json(args.out, results, config, [args.config, args.references,
                                               args.embeddings])
        print(f'run: complete={results["complete"]}; wrote {args.out}')
        return 0 if results['complete'] else 1
    if args.command == 'summarize':
        from .reporting import build_comparison, build_recommendation, render_comparison_markdown
        outputs = [args.out, args.json_out, args.recommendation_out]
        if len({path.resolve() for path in outputs}) != len(outputs):
            raise EnsembleError('summary outputs must have distinct destinations')
        for path in outputs:
            check_destination(path, config, [args.config, args.results])
        results = read_json(args.results)
        semantic_config, _ = load_semantic_config(
            config_reference(config['references']['semantic_config'], 'semantic_config'))
        context = load_protocol(semantic_config)
        comparison = build_comparison(results, config, context)
        recommendation = build_recommendation(comparison, results, config)
        write_markdown(args.out, render_comparison_markdown(comparison, recommendation),
                       config, [args.config, args.results, args.json_out,
                                args.recommendation_out])
        write_json(args.json_out, comparison, config,
                   [args.config, args.results, args.out, args.recommendation_out])
        write_json(args.recommendation_out, recommendation, config,
                   [args.config, args.results, args.out, args.json_out])
        print(f'summarize: wrote {args.out}')
        return 0
    if args.command == 'analyze-errors':
        from .reporting import analyze_errors
        check_destination(args.out, config, [args.config, args.results])
        results = read_json(args.results)
        semantic_config, _ = load_semantic_config(
            config_reference(config['references']['semantic_config'], 'semantic_config'))
        context = load_protocol(semantic_config)
        write_json(args.out, analyze_errors(results, config, context), config,
                   [args.config, args.results])
        print(f'analyze-errors: wrote {args.out}')
        return 0
    if args.command == 'audit':
        from .reporting import (build_audit, build_comparison,
                                render_audit_markdown)
        check_destination(args.out, config, [args.config, args.equivalence,
                                              args.results, args.markdown_out])
        check_destination(args.markdown_out, config, [args.config, args.equivalence,
                                                       args.results, args.out])
        results = read_json(args.results)
        equivalence = read_json(args.equivalence)
        semantic_config, _ = load_semantic_config(
            config_reference(config['references']['semantic_config'], 'semantic_config'))
        context = load_protocol(semantic_config)
        comparison = build_comparison(results, config, context)
        audit = build_audit(config, results.get('references'), equivalence,
                            results, comparison)
        write_json(args.out, audit, config, [args.config, args.equivalence,
                                             args.results, args.markdown_out])
        write_markdown(args.markdown_out, render_audit_markdown(audit), config,
                       [args.config, args.equivalence, args.results, args.out])
        print(f'audit: unresolved={len(audit["unresolved_items"])}; wrote {args.out}')
        return 0
    if args.command == 'verify':
        from .acceptance import verify_acceptance
        check_destination(args.out, config, [args.config, args.results])
        results = read_json(args.results)
        document = verify_acceptance(config, results, args.results.parent)
        write_json(args.out, document, config,
                   [args.config, args.results, args.results.parent / 'execution-evidence.json'])
        print(f'verify: complete={document["complete"]}; wrote {args.out}')
        return 0 if document['complete'] else 1
    raise EnsembleError(f'{args.command}: implementation is not available yet')
