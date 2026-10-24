"""Offline/live dispatcher for the Change 05 feasibility pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from ..data import ROOT
from .cache import (acquire, adopt_verified_units, freeze, load_snapshot,
                    replay)
from .config import EnrichmentError, load_config, check_all_references
from .io import check_destination, read_json, write_json, write_markdown
from .metadata import check_references_document, prepare_references
from .reporting import analyze, build_report, render_markdown, write_report_outputs
from .sources import OpenAlexAdapter, load_fixture

DEFAULT_CONFIG = ROOT / 'experiments/abstracts.json'


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    descriptions = {
        'prepare': 'register label-free metadata, protocol and preservation pins',
        'acquire': 'bounded resumable OpenAlex metadata collection',
        'freeze': 'verify raw units and publish a portable frozen snapshot',
        'analyze': 'offline protected coverage and quality analysis',
        'report': 'offline feasibility decision and handoff',
        'replay': 'offline reconstruction from frozen units only',
        'verify': 'offline acceptance evidence validation',
    }
    for command, description in descriptions.items():
        p = sub.add_parser(command, help=description)
        p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
        p.add_argument('--out', type=Path, required=True)
        if command == 'acquire':
            p.add_argument('--references', type=Path, required=True)
            p.add_argument('--cache', type=Path, required=True)
            p.add_argument('--transport-fixture', type=Path,
                           help='scripted local transport for tests/acceptance')
            p.add_argument('--receipt-out', type=Path,
                           help='write the acquisition receipt/resource summary')
            p.add_argument('--adopt-from', type=Path,
                           help='verified old cache whose unchanged units are adopted')
            p.add_argument('--priority-keys', type=Path,
                           help='JSON list of query keys to attempt first')
            mode = p.add_mutually_exclusive_group()
            mode.add_argument('--resume', action='store_true', default=True,
                              help='reuse verified complete units (default)')
            mode.add_argument('--fresh', action='store_true',
                              help='require a new acquisition destination')
        elif command == 'freeze':
            p.add_argument('--references', type=Path, required=True)
            p.add_argument('--cache', type=Path, required=True)
        elif command == 'analyze':
            p.add_argument('--snapshot', type=Path, required=True)
            p.add_argument('--audit-out', type=Path)
            p.add_argument('--audit-markdown-out', type=Path)
        elif command == 'report':
            p.add_argument('--snapshot', type=Path, required=True)
            p.add_argument('--quality', type=Path, required=True)
            p.add_argument('--json-out', type=Path, required=True)
        elif command in ('replay', 'verify'):
            p.add_argument('--snapshot', type=Path, required=True)
            if command == 'verify':
                p.add_argument('--report', type=Path, required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        config, checksum = load_config(args.config)
        return _dispatch(args, config, checksum)
    except (EnrichmentError, ValueError, OSError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


def _dispatch(args, config, checksum):
    if args.command == 'prepare':
        check_destination(args.out, config, [args.config])
        if args.out.exists():
            raise EnrichmentError('prepare requires a new reference destination')
        check_all_references(config)
        document = prepare_references(config, checksum)
        write_json(args.out, document, config, [args.config])
        print(f'prepare: wrote {args.out}')
        return 0
    if args.command == 'acquire':
        references = check_references_document(read_json(args.references))
        if references['config_sha256'] != checksum:
            raise EnrichmentError('references were prepared with a different config')
        fixture = load_fixture(args.transport_fixture) if args.transport_fixture else None
        if fixture is not None:
            adapter = OpenAlexAdapter(config, transport=fixture,
                                      sleeper=lambda seconds: None)
        else:
            adapter = OpenAlexAdapter(config)
        if args.adopt_from:
            adoption = adopt_verified_units(
                config, references, args.adopt_from, args.cache, adapter)
            print(f'adopt: units={adoption["adopted_units"]}/'
                  f'{adoption["old_units"]} old_receipts={adoption["old_receipts"]} '
                  f'skipped={len(adoption["skipped_query_keys"])}')
        priority_keys = ()
        if args.priority_keys:
            priority_keys = read_json(args.priority_keys)
            if (not isinstance(priority_keys, list)
                    or any(not isinstance(key, str) for key in priority_keys)):
                raise EnrichmentError('priority keys must be a JSON string list')
        result = acquire(config, references, args.cache, adapter,
                         fresh=args.fresh, priority_keys=tuple(priority_keys),
                         progress=lambda message: print(message, file=sys.stderr))
        if args.receipt_out:
            check_destination(args.receipt_out, config, [args.config, args.references])
            write_json(args.receipt_out, result, config,
                       [args.config, args.references, args.cache])
        print(f'acquire: responses={result["responses"]} '
              f'attempts={result["receipts"]} paused={result["paused_reason"]}')
        return 0 if result['paused_reason'] in (None, 'daily-cost-budget-exhausted',
                                                'source-daily-allowance-exhausted',
                                                'active-invocation-budget-exhausted',
                                                'total-attempt-budget-exhausted') else 1
    if args.command == 'freeze':
        references = check_references_document(read_json(args.references))
        if references['config_sha256'] != checksum:
            raise EnrichmentError('references were prepared with a different config')
        index = freeze(config, references, args.cache, args.out)
        print(f'freeze: wrote {args.out} papers={index["counts"]["papers"]} '
              f'usable={index["counts"]["usable_abstracts"]}')
        return 0
    if args.command == 'analyze':
        quality = analyze(config, args.snapshot)
        check_destination(args.out, config, [args.config, args.snapshot])
        write_json(args.out, quality, config, [args.config, args.snapshot])
        if args.audit_out:
            check_destination(args.audit_out, config,
                              [args.config, args.snapshot, args.out])
            write_json(args.audit_out, quality['audit'], config,
                       [args.config, args.snapshot, args.out])
        if args.audit_markdown_out:
            check_destination(args.audit_markdown_out, config,
                              [args.config, args.snapshot, args.out])
            write_markdown(args.audit_markdown_out, render_audit_markdown(
                quality['audit']), config, [args.config, args.snapshot, args.out])
        print(f'analyze: wrote {args.out}')
        return 0
    if args.command == 'report':
        quality = read_json(args.quality)
        report = build_report(config, args.snapshot, quality)
        outputs = [args.out, args.json_out]
        if len({path.resolve() for path in outputs}) != len(outputs):
            raise EnrichmentError('report outputs must be distinct')
        for path in outputs:
            check_destination(path, config,
                              [args.config, args.snapshot, args.quality])
        write_report_outputs(config, report, quality, args.out, args.json_out)
        print(f'report: recommendation={report["recommendation"]}; wrote {args.out}')
        return 0
    if args.command == 'replay':
        check_destination(args.out, config, [args.config, args.snapshot])
        index = replay(config, args.snapshot, args.out)
        print(f'replay: wrote {args.out} provenance={index["snapshot_provenance_identity"]}')
        return 0
    if args.command == 'verify':
        from .acceptance import verify_acceptance
        check_destination(args.out, config,
                          [args.config, args.snapshot, args.report])
        document = verify_acceptance(config, checksum, args.snapshot,
                                     args.report, args.out)
        print(f'verify: complete={document["complete"]}; wrote {args.out}')
        return 0 if document['complete'] else 1
    raise EnrichmentError(f'{args.command}: not implemented')


def render_audit_markdown(audit):
    import json
    lines = [
        '# Bibliographic audit packet',
        '',
        f'Selected {audit["selected_count"]} of at most {audit["max_examples"]} '
        'non-reserved development/test confirmed matches.',
        'No personal-relevance judgment and no test label is present.',
        '',
    ]
    for example in audit['selected']:
        lines += [
            f'## {example["dataset"]} {example["id"]}',
            '',
            f'- Input title: {example["title"]}',
            f'- Accepted work: `{example["accepted_work_id"]}` '
            f'({example["confidence_class"]})',
            f'- Venue/year: {example["venue"]} / {example["input_year"]}',
            f'- Checks: `{json.dumps(example["checks"], sort_keys=True)}`',
            f'- Content: {example["content_status"]} '
            f'({example["abstract_token_count"]} tokens)',
            '',
        ]
    lines += ['## Full conflict counts', '', '```json',
              json.dumps(audit['full_conflict_counts'], indent=2, sort_keys=True),
              '```', '', '## Limitations', '']
    lines += [f'- {item}' for item in audit['limitations']]
    lines.append('')
    return '\n'.join(lines)
