"""Development-only Phase 4 pilot dispatcher; no final/test or submission mode."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ..classical import load_context
from ..data import ROOT, sha256
from .analysis import build_analysis, render_markdown
from .config import (PilotError, load_config, load_references, reference_path)
from .embeddings import (embedding_material, extract_enriched_bge,
                         load_enriched_bge)
from .io import check_destination, read_json, write_json, write_markdown
from .runner import (prepare_references, replay_fit, run_pilot,
                     validate_results_identities)
from .snapshot import build_development_pool

DEFAULT_CONFIG = ROOT / 'experiments/enriched_pilot.json'


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    descriptions = {
        'prepare': 'freeze snapshot/text/reference identities without fitting',
        'encode': 'extract pinned BGE vectors from frozen enriched development text',
        'run': 'fit fixed outer pilot configurations from cached vectors',
        'report': 'compute paired/missingness diagnostics and render the report',
        'verify': 'fresh-fit replay and acceptance checks',
    }
    for command, description in descriptions.items():
        p = sub.add_parser(command, help=description)
        p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
        p.add_argument('--out', type=Path, required=True)
        if command in ('encode', 'run'):
            p.add_argument('--references', type=Path, required=True)
        if command == 'encode':
            p.add_argument('--fresh', action='store_true')
        elif command == 'run':
            p.add_argument('--embeddings', type=Path, required=True)
            p.add_argument('--fresh', action='store_true')
        elif command == 'report':
            p.add_argument('--results', type=Path, required=True)
            p.add_argument('--embeddings', type=Path, required=True)
            p.add_argument('--json-out', type=Path, required=True)
        elif command == 'verify':
            p.add_argument('--references', type=Path, required=True)
            p.add_argument('--results', type=Path, required=True)
            p.add_argument('--embeddings', type=Path, required=True)
            p.add_argument('--report', type=Path, required=True)
            p.add_argument('--json-out', type=Path, required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        config, checksum = load_config(args.config)
        return _dispatch(args, config, checksum)
    except (PilotError, ValueError, OSError, KeyError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


def _validate_references(config, checksum, path):
    references = read_json(path)
    if references.get('configuration_checksum') != checksum:
        raise PilotError('references configuration checksum differs')
    if references.get('configuration') != config:
        raise PilotError('references configuration body differs')
    context = load_context(reference_path(config['references']['classical_config']))
    pool = build_development_pool(config, context)
    if references.get('text_pool', {}).get('text_fingerprints') != [
            list(pair) for pair in pool.text_fingerprints]:
        raise PilotError('references text fingerprints differ from the snapshot')
    if references.get('snapshot', {}).get('feature_input_identity') != pool.feature_input_identity:
        raise PilotError('references feature identity differs')
    return references, context, pool


def _dispatch(args, config, checksum):
    if args.command == 'prepare':
        check_destination(args.out, config)
        if args.out.exists():
            raise PilotError('prepare requires a new reference destination')
        document = prepare_references(config, checksum)
        write_json(args.out, document, config)
        print(f'prepare: wrote {args.out}')
        return 0
    if args.command == 'encode':
        references, context, pool = _validate_references(
            config, checksum, args.references)
        if references.get('accepted_title_bge') is None:
            raise PilotError('references lack accepted title-only evidence')
        document, counts = extract_enriched_bge(
            config, checksum, pool, args.out, fresh=args.fresh,
            protected=[args.config, args.references])
        print(f'encode: wrote/verified {args.out}: {counts}')
        return 0
    if args.command == 'run':
        references = read_json(args.references)
        if args.out.exists():
            raise PilotError('run requires a new destination')
        check_destination(args.out, config, [args.references, args.embeddings])
        results = run_pilot(config, checksum, references, args.embeddings)
        results['references'] = {
            'path': str(args.references.resolve()),
            'sha256': sha256(args.references),
        }
        results['inputs']['embeddings']['path'] = str(args.embeddings.resolve())
        results['inputs']['embeddings']['sha256'] = sha256(args.embeddings)
        write_json(args.out, results, config,
                   [args.references, args.embeddings])
        print(f'run: wrote {args.out}')
        return 0
    if args.command == 'report':
        outputs = [args.out, args.json_out]
        if len({path.resolve() for path in outputs}) != len(outputs):
            raise PilotError('report outputs must have distinct destinations')
        results = read_json(args.results)
        context = load_context(reference_path(config['references']['classical_config']))
        pool = build_development_pool(config, context)
        validate_results_identities(config, checksum, results, context, pool,
                                    args.embeddings)
        analysis = build_analysis(config, results, context, pool, args.embeddings,
                                  args.results)
        markdown = render_markdown(analysis, results)
        write_json(args.json_out, analysis, config,
                   [args.results, args.embeddings, args.out])
        write_markdown(args.out, markdown, config,
                       [args.results, args.embeddings, args.json_out])
        print(f'report: wrote {args.out}')
        return 0
    if args.command == 'verify':
        results = read_json(args.results)
        context = load_context(reference_path(config['references']['classical_config']))
        pool = build_development_pool(config, context)
        validate_results_identities(config, checksum, results, context, pool,
                                    args.embeddings)
        replay = replay_fit(config, results, context, pool, args.embeddings)
        analysis = build_analysis(config, results, context, pool, args.embeddings,
                                  args.results)
        saved_analysis = read_json(args.json_out)
        if saved_analysis != analysis:
            raise PilotError('saved analysis differs from fresh recomputation')
        expected_markdown = render_markdown(analysis, results)
        report_text = args.report.read_text(encoding='utf-8') if args.report.is_file() else None
        report_sha = sha256(args.report) if report_text is not None else None
        reference_sha = sha256(args.references) if args.references.is_file() else None
        checks = {
            'configuration': sha256(args.config) == checksum,
            'references': reference_sha is not None
            and results.get('references', {}).get('sha256') == reference_sha,
            'results_complete': results.get('complete') is True,
            'report_replay': report_text == expected_markdown,
            'feature_input_identity': results['identities'][
                'feature_input_identity'] == config['expected_identities'][
                    'feature_input_identity'],
            'snapshot_identity': results['identities'][
                'snapshot_provenance_identity'] == config['expected_identities'][
                    'snapshot_provenance_identity'],
            'embedding_identity': results['inputs']['embeddings']['sha256']
            == sha256(args.embeddings)
            and results['inputs']['embeddings']['identity']
            == results['identities']['embedding_identity'],
            'fresh_fit_replay': replay['outer_rows'] == 10,
            'analysis_replay': saved_analysis == analysis,
            'report_present': report_sha is not None,
            'final_performance_unmeasured': results.get('final_performance')
            == 'unmeasured',
            'private_performance_unknown': results.get('private_performance')
            == 'unknown',
            'public_feedback_absent': results.get('public_feedback')
            == 'none used',
            'no_automatic_followup': True,
        }
        document = {
            'schema_version': 1,
            'kind': 'limited enriched-reading pilot acceptance',
            'complete': all(checks.values()),
            'checks': checks,
            'replay': replay,
            'report_sha256': report_sha,
            'configuration_checksum': checksum,
            'identities': results['identities'],
            'final_performance': 'unmeasured',
            'private_performance': 'unknown',
            'phase4_scope': 'limited_exploratory_pilot',
            'automatic_followup': False,
        }
        write_json(args.out, document, config,
                   [args.results, args.embeddings, args.report, args.json_out])
        print(f'verify: complete={document["complete"]}; wrote {args.out}')
        return 0 if document['complete'] else 1
    raise PilotError(f'unknown command {args.command}')


if __name__ == '__main__':
    raise SystemExit(main())
