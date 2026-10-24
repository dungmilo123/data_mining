"""Label-free acquisition manifest and development-label guard.

Acquisition and planning receive only immutable six-field ``Paper`` records.
Labels are materialized exclusively through the accepted ``DevelopmentLabels``
guard, which raises on reserved-final IDs and on IDs outside development.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..classical import DevelopmentLabels, FinalLabelAccessError
from ..data import (INPUTS, ROOT, check_identities, load_papers, load_template,
                    sha256)
from ..splits import fingerprint, normalize_title
from .config import (EnrichmentError, check_all_references, load_config,
                     policy_fingerprints, reference_path)
from .io import preservation_inventory, read_json
from .matching import build_query_plan


def load_acquisition_papers():
    """Load validated metadata; the returned values never carry labels."""
    train = load_papers(INPUTS['train.csv'], True)
    test = load_papers(INPUTS['test_formatted.csv'])
    template = load_template(INPUTS['Submission.csv'])
    check_identities(train, test, template)
    return tuple(train.papers) + tuple(test.papers)


def paper_record(paper, dataset):
    return {
        'id': paper.id,
        'title': paper.title,
        'venue': paper.venue,
        'year': paper.year,
        'authors': paper.authors,
        'doi': paper.doi,
        'dataset': dataset,
        'metadata_fingerprint': paper_fingerprint(paper),
    }


def paper_fingerprint(paper):
    return fingerprint({
        'id': paper.id, 'title': paper.title, 'venue': paper.venue,
        'year': paper.year, 'authors': paper.authors, 'doi': paper.doi,
    })


def build_manifest(train_papers, test_papers, dataset_checksums=None):
    records = [paper_record(paper, 'train') for paper in train_papers]
    records += [paper_record(paper, 'test') for paper in test_papers]
    records.sort(key=lambda item: item['id'])
    if len(records) != 3090:
        raise EnrichmentError(
            f'acquisition manifest must contain exactly 3,090 papers, got {len(records)}')
    if len({item['id'] for item in records}) != len(records):
        raise EnrichmentError('acquisition manifest contains duplicate IDs')
    if any('Label' in item or 'label' in item for item in records):
        raise EnrichmentError('acquisition manifest must not carry labels')
    if sum(item['dataset'] == 'train' for item in records) != 2494:
        raise EnrichmentError('acquisition manifest must contain 2,494 train papers')
    if sum(item['dataset'] == 'test' for item in records) != 596:
        raise EnrichmentError('acquisition manifest must contain 596 test papers')
    return {
        'schema_version': 1,
        'kind': 'label-free acquisition manifest',
        'labels_included': False,
        'ordered_ids': [item['id'] for item in records],
        'metadata_fingerprint': fingerprint([
            {key: item[key] for key in (
                'id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset',
                'metadata_fingerprint')} for item in records]),
        'dataset_checksums': dataset_checksums or {},
        'populations': {
            'train': 2494, 'test': 596, 'total': 3090,
            'venues': dict(sorted(Counter(item['venue'] for item in records).items())),
        },
        'papers': records,
    }


def validate_accepted_protocol(config):
    """Replay accepted manifests read-only and summarize their memberships."""
    from ..classical import ClassicalError, load_context
    from ..semantic import SemanticError, validate_protocol
    classical_config = reference_path(config['references']['classical_config'])
    inner = reference_path(config['references']['inner_splits'])
    try:
        context = load_context(classical_config, inner_path=inner)
        summary = validate_protocol(context, {
            'outer_order': [partition['id'] for partition in context.manifest['partitions']
                            if partition['role'] != 'reserved-final'],
        })
    except (ClassicalError, SemanticError) as exc:
        raise EnrichmentError(f'accepted protocol validation failed: {exc}') from exc
    memberships = {}
    for partition in context.manifest['partitions']:
        memberships[partition['id']] = {
            'role': partition['role'],
            'validation_ids': list(partition['validation_ids']),
            'train_ids': list(partition['train_ids']),
        }
    for partition in context.inner['partitions']:
        memberships[partition['id']] = {
            'role': 'development-inner',
            'validation_ids': list(partition['validation_ids']),
            'train_ids': list(partition['train_ids']),
            'parent_outer_id': partition['parent_outer_id'],
        }
    reserved = sorted(context.reserved)
    if len(reserved) != 298:
        raise EnrichmentError('reserved-final membership must contain 298 papers')
    outer_partitions = [partition for partition in context.manifest['partitions']
                        if partition['role'] != 'reserved-final']
    if (len(context.papers) - len(reserved) != 2196 or len(outer_partitions) != 10
            or any(len(partition['validation_ids']) != 298
                   for partition in outer_partitions)):
        raise EnrichmentError('development outer memberships are incomplete')
    return {
        'outer_order': summary['outer_ids'],
        'inner_ids': summary['inner_ids'],
        'outer_count': summary['outer_count'],
        'inner_count': summary['inner_count'],
        'development_size': summary['development_size'],
        'reserved_final_size': len(reserved),
        'outer_training_size': summary['outer_training_size'],
        'inner_training_size': summary['inner_training_size'],
        'validation_size': summary['validation_size'],
        'retained_iclp_training_rows': summary['retained_iclp_training_rows'],
        'membership_fingerprint': fingerprint({
            'outer': summary['outer_ids'], 'inner': summary['inner_ids'],
            'memberships': memberships}),
        'memberships': memberships,
        'reserved_final_ids': reserved,
        'final_excluded': True,
        'groups_intact': True,
    }


def prepare_references(config, config_checksum):
    """Build the immutable, label-free preparation document."""
    paths = check_all_references(config)
    train = load_papers(paths['train_csv'], True)
    test = load_papers(paths['test_formatted'], False)
    template = load_template(paths['submission_template'])
    check_identities(train, test, template)
    manifest = build_manifest(train.papers, test.papers, {
        name: sha256(path) for name, path in paths.items()})
    protocol = validate_accepted_protocol(config)
    acquisition_plan = build_query_plan(manifest, config)
    inventory = preservation_inventory(config)
    document = {
        'schema_version': 1,
        'kind': 'abstract-enrichment preparation references',
        'config_sha256': config_checksum,
        'lock_sha256': sha256(ROOT / 'uv.lock'),
        'protocol_version': config['protocol_version'],
        'source_documentation': config['source']['documentation'],
        'source_access': {
            'environment_key': config['source']['access']['environment_key'],
            'anonymous_allowed': config['source']['access']['anonymous_allowed'],
            'daily_allowance_usd': config['source']['access']['daily_allowance_usd'],
            'cost_per_1000_usd': config['source']['access']['cost_per_1000_usd'],
            'rights': config['source']['access']['rights'],
        },
        'policy_fingerprints': policy_fingerprints(config),
        'references': {
            name: {'path': str(reference_path(reference)), 'sha256': reference['sha256']}
            for name, reference in config['references'].items()},
        'manifest': manifest,
        'acquisition_plan': acquisition_plan,
        'protocol': protocol,
        'preservation_inventory': inventory,
        'claim_limits': config['claim_limits'],
    }
    _assert_no_labels(document)
    document['references_sha256'] = fingerprint(document)
    return document


def check_references_document(document):
    if not isinstance(document, dict) or 'references_sha256' not in document:
        raise EnrichmentError('references document has no self identity')
    expected = document['references_sha256']
    payload = {key: value for key, value in document.items()
               if key != 'references_sha256'}
    if fingerprint(payload) != expected:
        raise EnrichmentError('references document checksum drift')
    return document


def _assert_no_labels(value, location='references'):
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() == 'label' or key.lower() == 'labels':
                raise EnrichmentError(f'{location}.{key}: labels are forbidden')
            _assert_no_labels(child, f'{location}.{key}')
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_no_labels(child, f'{location}[{index}]')


def reserved_ids(config):
    document = read_json(reference_path(config['references']['foundation_splits']))
    reserved = [partition for partition in document['partitions']
                if partition['role'] == 'reserved-final']
    if len(reserved) != 1 or len(reserved[0]['validation_ids']) != 298:
        raise EnrichmentError('foundation manifest has invalid reserved-final membership')
    return frozenset(reserved[0]['validation_ids'])


def development_guard(config, papers):
    """Build the accepted raising guard for development-only label joins."""
    dataset = load_papers(reference_path(config['references']['train_csv']), True)
    reserved = reserved_ids(config)
    records = {paper.id: paper for paper in papers}
    groups = {normalize_title(records[identity].title) for identity in reserved}
    return DevelopmentLabels.from_mapping(dataset.labels, reserved, groups)


def development_labels(guard, papers, ids):
    """Return development labels only after both ID and title-group checks."""
    records = {paper.id: paper for paper in papers}
    ordered = tuple(sorted(ids))
    try:
        values = guard.labels_for(ordered)
    except FinalLabelAccessError as exc:
        raise EnrichmentError(str(exc)) from exc
    for identity in ordered:
        title_group = normalize_title(records[identity].title)
        if title_group in guard.reserved_title_groups:
            raise EnrichmentError(
                f'protected final title group requested for {identity!r}')
    return values


def population_ids(manifest, config):
    reserved = reserved_ids(config)
    ordered = tuple(manifest['ordered_ids'])
    train = tuple(item['id'] for item in manifest['papers'] if item['dataset'] == 'train')
    test = tuple(item['id'] for item in manifest['papers'] if item['dataset'] == 'test')
    development = tuple(identity for identity in train if identity not in reserved)
    if len(development) != 2196:
        raise EnrichmentError('development population must contain 2,196 papers')
    return {
        'train': train,
        'development': development,
        'test': test,
        'reserved_final': tuple(sorted(reserved)),
        'ordered': ordered,
    }


def manifest_index(manifest):
    return {item['id']: item for item in manifest['papers']}
