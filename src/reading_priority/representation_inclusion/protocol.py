"""Separate label-free plan and post-smoke scientific seals."""
from __future__ import annotations

from ..splits import fingerprint, normalize_title
from .config import RepresentationError, validate_config


def seal(document):
    return {**document, 'identity': fingerprint(document)}


def verify_seal(document):
    material = {k: v for k, v in document.items() if k != 'identity'}
    if document.get('identity') != fingerprint(material):
        raise RepresentationError('seal identity drift')
    return material


def preflight_plan(config, checksum, references, titles):
    validate_config(config)
    if not references.get('passed') or len(titles) != 2196:
        raise RepresentationError('verified reference replay and development titles required')
    if list(titles) != sorted(titles) or len({i for i, _ in titles}) != 2196:
        raise RepresentationError('preflight requires exact unique lexical development IDs')
    chosen, seen = [], set()
    for identity, title in titles:
        group = normalize_title(title)
        if group not in seen:
            chosen.append([identity, title])
            seen.add(group)
        if len(chosen) == 16:
            break
    return seal({'schema_version': 1, 'kind': 'preflight-plan',
                 'configuration': config, 'configuration_sha256': checksum,
                 'references_identity': references['identity'],
                 'development_titles_sha256': fingerprint(titles), 'smoke_titles': chosen,
                 'state': 'preflight-planned', 'permits_bulk': False,
                 'permits_supervised': False, 'permits_outer_scoring': False})


def scientific_protocol(plan, models, resources, runtimes, source):
    verify_seal(plan)
    config = validate_config(plan['configuration'])
    if (plan.get('kind') != 'preflight-plan' or set(resources) != set(config['registry'])
            or set(runtimes) != {'main', 'specter2'}):
        raise RepresentationError('complete preflight/assets/runtime evidence required')
    for candidate, receipt in resources.items():
        verify_seal(receipt)
        if (receipt.get('candidate') != candidate
                or receipt.get('plan_identity') != plan['identity']
                or receipt.get('status') not in ('feasible', 'infeasible')
                or not receipt.get('evidence')):
            raise RepresentationError('candidate lacks evidence-backed feasibility')
        if candidate == 'A' and receipt['status'] != 'feasible':
            raise RepresentationError('A must remain a verified cache-only reference')
        if candidate != 'A' and receipt['status'] == 'feasible':
            budget = config['budget']
            if (receipt.get('smoke_rows') != 48
                    or receipt.get('peak_rss_bytes', float('inf')) > budget['max_worker_rss_bytes']
                    or receipt.get('estimated_seconds', float('inf')) > 7200
                    or receipt.get('checks_passed') is not True
                    or candidate not in models):
                raise RepresentationError('candidate smoke/budget/assets incomplete')
    return seal({'schema_version': 1, 'kind': 'scientific-protocol',
                 'plan_identity': plan['identity'], 'configuration': config,
                 'models': models, 'resources': resources, 'runtimes': runtimes,
                 'source': source, 'state': 'protocol-sealed',
                 'preflight_checks_passed': True,
                 'corrective_retry_identity': (plan.get('corrective_retry') or {}).get('identity'),
                 'permits_outer_scoring': False})


def require_outer_choices(protocol, choices):
    verify_seal(protocol)
    if protocol.get('kind') != 'scientific-protocol' or choices is None:
        raise RepresentationError('outer scoring requires sealed scientific protocol and inner choices')
    verify_seal(choices)
    config = validate_config(protocol['configuration'])
    if (choices.get('protocol_identity') != protocol['identity']
            or set(choices.get('outer_winners', {})) != set(config['outer_order'])
            or choices.get('state') != 'inner-choices-sealed'
            or not choices.get('deployment_preference')):
        raise RepresentationError('outer scoring requires matching complete inner choices')
    return choices


def prepare(config, checksum, run, *, corrective_retry=None):
    from pathlib import Path
    from .authority import authority_finding
    from .io import inventory, source_identity, verify_inventory, write_json
    from .population import DevelopmentScope
    from .references import verify_references
    run = Path(run)
    if run.exists() and any(run.iterdir()):
        raise RepresentationError('prepare requires a fresh empty run namespace')
    before = inventory()
    accepted, _, references = verify_references()
    scope = DevelopmentScope.from_context(accepted['context'])
    plan = preflight_plan(config, checksum, references, scope.titles)
    plan = seal({**verify_seal(plan), 'source': source_identity(),
                 'population_identity': scope.identity,
                 **({'corrective_retry': corrective_retry} if corrective_retry is not None else {})})
    finding = authority_finding()
    verify_inventory(before)
    for name, document in [('preservation', before), ('references', references),
                            ('authority-finding', finding), ('preflight-plan', plan)]:
        write_json(run / f'{name}.json', document, run)
    return plan
