"""Shared deterministic fixtures for Change 05 tests (no live API calls)."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

from reading_priority.abstract_enrichment.acceptance import (
    enrichment_source_fingerprint)
from reading_priority.abstract_enrichment.cache import unit_checksum
from reading_priority.abstract_enrichment.config import load_config
from reading_priority.abstract_enrichment.io import (
    read_json, verify_inventory, write_json)
from reading_priority.abstract_enrichment.matching import build_query_plan
from reading_priority.abstract_enrichment.metadata import (
    check_references_document, prepare_references)
from reading_priority.splits import fingerprint


def config_and_checksum():
    return load_config('experiments/abstracts.json')


def prepared_references():
    config, checksum = config_and_checksum()
    key = hashlib.sha256(
        (checksum + enrichment_source_fingerprint()).encode()).hexdigest()[:16]
    root = Path(tempfile.gettempdir()) / 'abstract-enrichment-tests'
    root.mkdir(exist_ok=True)
    path = root / f'references-{key}.json'
    if path.is_file():
        document = check_references_document(read_json(path))
        if verify_inventory(document['preservation_inventory'], config)['passed']:
            return document
    document = prepare_references(config, checksum)
    write_json(path, document)
    return document


def small_references(config, references, count=6):
    manifest = deepcopy(references['manifest'])
    papers = manifest['papers'][:count]
    manifest['papers'] = papers
    manifest['ordered_ids'] = [item['id'] for item in papers]
    manifest['metadata_fingerprint'] = fingerprint([
        {key: item[key] for key in (
            'id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset',
            'metadata_fingerprint')} for item in papers])
    manifest['populations'] = {'subset': len(papers), 'labels_included': False}
    small = {
        'schema_version': 1,
        'kind': 'abstract-enrichment test subset references',
        'config_sha256': references['config_sha256'],
        'lock_sha256': references.get('lock_sha256'),
        'protocol_version': references['protocol_version'],
        'policy_fingerprints': references['policy_fingerprints'],
        'manifest': manifest,
        'acquisition_plan': build_query_plan(manifest, config),
    }
    small['references_sha256'] = fingerprint(small)
    return small


def abstract_index(text):
    index = {}
    for position, token in enumerate(text.split()):
        index.setdefault(token, []).append(position)
    return index


def abstract_text(seed, tokens=40):
    words = []
    for index in range(tokens):
        words.append(f'w{seed % 97}{index}')
    return ' '.join(words)


def fake_work(paper, abstract=True):
    authors = [part.strip() for part in paper['authors'].split(',') if part.strip()]
    return {
        'id': f'https://openalex.org/W{paper["id"]}',
        'doi': ('https://doi.org/' + paper['doi'].casefold()
                if paper['doi'].startswith('10.') else None),
        'display_name': paper['title'],
        'publication_year': paper['year'],
        'authorships': [{'author': {'display_name': name}} for name in authors],
        'primary_location': {'source': {'display_name': paper['venue'],
                                        'type': 'conference'}},
        'type': 'article',
        'abstract_inverted_index': (abstract_index(abstract_text(int(paper['id'])))
                                    if abstract else None),
    }


def response_unit(config, references, paper_id, route_index, work=None,
                  status=200, body=None, retrieved_utc='2026-10-24T00:00:00+00:00'):
    route = references['acquisition_plan']['papers'][paper_id]['routes'][route_index]
    if route.get('query_key') is None:
        return None, None
    query = references['acquisition_plan']['queries'][route['query_key']]
    if body is None:
        if query['route'] == 'doi' and work is not None:
            body = json.dumps(work)
        else:
            payload = {'meta': {'count': 1 if work else 0, 'per_page': 20,
                                'cost_usd': 0.0},
                       'results': [work] if work else []}
            body = json.dumps(payload)
    unit = {
        'schema_version': 1,
        'kind': 'openalex-response-unit',
        'query_key': query['query_key'],
        'query': {'url': query['url'], 'semantic': query['semantic'],
                  'route': query['route'], 'route_index': route_index},
        'status': status,
        'headers': {'content-type': 'application/json'},
        'body_text': body,
        'body_sha256': hashlib.sha256(body.encode('utf-8')).hexdigest(),
        'source_body_sha256': hashlib.sha256(body.encode('utf-8')).hexdigest(),
        'redacted': False,
        'meta': {'count': 1 if work else 0, 'per_page': 20, 'cost_usd': 0.0},
        'count': 1 if work else 0,
        'truncated': False,
        'retrieved_utc': retrieved_utc,
        'attempts': 1,
        'cost_usd': 0.0,
        'cost_source': 'response',
        'access_mode': 'anonymous',
        'identity_sha256': '0' * 64,
    }
    unit['checksum'] = unit_checksum(unit)
    return query['query_key'], unit


def confirmed_units(config, references, paper_ids):
    units = {}
    papers = {item['id']: item for item in references['manifest']['papers']}
    for paper_id in paper_ids:
        paper = papers[paper_id]
        plan = references['acquisition_plan']['papers'][paper_id]
        route_index = 0 if plan['routes'][0].get('query_key') else 1
        key, unit = response_unit(config, references, paper_id, route_index,
                                  work=fake_work(paper))
        if key:
            units[key] = unit
    return units
