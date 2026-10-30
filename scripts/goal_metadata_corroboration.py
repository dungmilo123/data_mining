"""Strict offline two-source identity corroboration for missing abstracts.

This module implements the new explicit confidence tier
``confirmed-source-id-corroborated``.  A record is accepted only when:

* the original metadata field ``doi`` carries an exact Semantic Scholar paper
  hash and a cached ``s2-paperhash`` lookup for that exact hash returned the
  same ``paperId``;
* a cached OpenAlex response bound to the same original paper id contains a
  work whose nonempty, valid DOI, normalized title and year agree with the
  canonical Semantic Scholar work;
* the canonical Semantic Scholar authors are nonempty, the existing matcher
  independently confirms the OpenAlex candidate, and any disagreement with the
  original author field is recorded explicitly rather than hidden;
* both raw response units, their lookup bindings, checksums and file hashes
  replay exactly.

The helper never calls the network, never reads dataset labels and never
imports ``goal_metadata_corpus`` (the compiler imports this module instead).
The builder CLI scans cached response units, verifies current metadata against
a frozen corpus, skips already-covered records and writes immutable accepted
records, byte-identical supporting responses and a bounded summary.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from reading_priority.abstract_enrichment.abstracts import (  # noqa: E402
    exact_fingerprint, whitespace_fingerprint)
from reading_priority.abstract_enrichment.config import (  # noqa: E402
    EnrichmentError, load_config)
from reading_priority.abstract_enrichment.matching import (  # noqa: E402
    candidate_from_work, evaluate_candidates, normalize_doi, normalize_name,
    normalize_title, plan_routes, split_authors)

import goal_metadata_acquire as acquisition  # noqa: E402

CONFIDENCE = 'confirmed-source-id-corroborated'
CORROBORATION_SCHEMA_VERSION = 1
SUMMARY_SCHEMA_VERSION = 1
SUMMARY_KIND = 'label-free metadata id corroboration build'
RESPONSE_UNIT_KIND = 'metadata-acquisition-response-unit'

DEFAULT_TRAIN = ROOT / 'datasets/train.csv'
DEFAULT_TEST = ROOT / 'datasets/test_formatted.csv'
DEFAULT_CONFIG = ROOT / 'experiments/abstracts.json'

OPENALEX_KINDS = (
    'openalex-doi', 'openalex-work-id', 'openalex-title-year',
    'openalex-title')
S2_KINDS = ('s2-batch',)
OPENALEX_SOURCE = 'openalex'
S2_SOURCE = 'semantic-scholar'

IDENTITY_KEYS = ('id', 'title', 'venue', 'year', 'authors', 'doi')
DATASET_KEY = 'dataset'
CANDIDATE_KEYS = (
    'work_id', 'title', 'year', 'doi', 'authors', 'source_names', 'type',
    'external_ids', 'corpus_id', 'url')

REQUIRED_S2_FIELDS = frozenset({
    'paperId', 'title', 'year', 'authors', 'externalIds', 'abstract'})
REQUIRED_OA_FIELDS = frozenset({
    'id', 'doi', 'display_name', 'publication_year', 'authorships',
    'abstract_inverted_index'})

STRICT_RULES = (
    's2-paperhash-lookup-requires-exact-returned-paper-id',
    's2-canonical-title-year-doi-and-authors-required',
    'openalex-lookup-must-bind-the-same-original-paper-id',
    'nonempty-valid-doi-must-agree-across-original-s2-and-openalex',
    'canonical-title-and-year-must-equal-original-exactly',
    'canonical-source-authors-must-be-nonempty-and-matcher-confirmed',
    'original-author-disagreement-recorded-not-authoritative',
    'ambiguous-version-or-tampered-evidence-refused',
    'raw-checksums-file-hashes-and-abstract-replay-verified',
)

# The provider body is verbatim text and may legitimately contain words such
# as "relevance" as abstract token keys.  Only the acquisition unit metadata
# is checked for label fields; abstract text itself is not a label channel.
LABEL_GUARD_EXEMPT = frozenset({'body', 'body_text', 'body_base64'})

MAX_SUMMARY_REJECTIONS = 200
MAX_SUMMARY_SKIPPED = 200
MAX_SUMMARY_FILES = 2000

_RESPONSE_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,199}\.json$')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_INTEGER = re.compile(r'^[+-]?[0-9]+$')
_S2_LOOKUP_TOKEN = re.compile(r'^[0-9a-f]{40}$')


class CorroborationError(ValueError):
    """Any failure to prove the two-source identity or build a corpus."""


def _now():
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def _sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path):
    return _sha256_bytes(Path(path).read_bytes())


def _sha256_text(text):
    return _sha256_bytes(text.encode('utf-8'))


def _display(path):
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except (OSError, ValueError):
        return str(path)


def _fail(reason):
    raise CorroborationError(reason)


def _require(condition, reason):
    if not condition:
        raise CorroborationError(reason)


def _reject_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CorroborationError(f'duplicate-json-field:{key}')
        result[key] = value
    return result


def _reject_constant(value):
    raise CorroborationError(f'non-finite-json-number:{value}')


def _load_json_bytes(data, label):
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise CorroborationError(f'{label}-not-utf8') from exc
    try:
        return json.loads(
            text, object_pairs_hook=_reject_pairs,
            parse_constant=_reject_constant)
    except CorroborationError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise CorroborationError(f'{label}-invalid-json') from exc


def _load_json_file(path, label):
    try:
        return _load_json_bytes(Path(path).read_bytes(), label)
    except OSError as exc:
        raise CorroborationError(f'{label}-unreadable') from exc


def _normalized_title(value):
    if not isinstance(value, str):
        return None
    try:
        return normalize_title(value)
    except (EnrichmentError, TypeError, AttributeError):
        return None


def _normalized_doi(value):
    try:
        return normalize_doi(value if isinstance(value, str) else '')
    except (TypeError, AttributeError):
        return {'valid': False, 'normalized': None, 'input': value}


def _valid_doi(value):
    result = _normalized_doi(value)
    return result['normalized'] if result['valid'] else None


def _integer_year(value):
    return (value if isinstance(value, int) and not isinstance(value, bool)
            else None)


def _paper_id(paper):
    value = paper.get('id') if isinstance(paper, dict) else None
    return str(value) if value is not None else None


def _assert_unit_metadata_label_free(unit, label='response-unit'):
    payload = {key: value for key, value in unit.items()
               if key not in LABEL_GUARD_EXEMPT}
    try:
        acquisition._assert_no_label_fields(payload, label)
    except acquisition.AcquisitionError as exc:
        raise CorroborationError(
            f'{label}-label-bearing:{exc}') from exc


def _response_file_parts(relative):
    if not isinstance(relative, str) or not relative:
        _fail('response-path-missing')
    parts = Path(relative).parts
    if (len(parts) != 2 or parts[0] != 'responses'
            or not _RESPONSE_NAME.fullmatch(parts[1])):
        _fail('response-path-invalid')
    return parts[0], parts[1]


def _response_path(acquisition_dir, relative):
    directory, name = _response_file_parts(relative)
    base = Path(acquisition_dir)
    try:
        resolved_base = base.resolve()
    except OSError as exc:
        raise CorroborationError('acquisition-directory-invalid') from exc
    path = resolved_base / directory / name
    if not path.is_file():
        _fail('response-file-missing')
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise CorroborationError('response-file-unreadable') from exc
    if not resolved.is_relative_to(resolved_base):
        _fail('response-file-outside-acquisition')
    return resolved


def _verify_body_sha(unit):
    """Bind the stored body hash to the representation kept in the unit.

    Acquisition units keep a parsed ``body`` and not the original provider
    bytes, so the original body hash cannot be recomputed from the parsed
    object.  For that representation the recorded ``body_sha256`` must equal
    the unredacted ``source_body_sha256`` and the whole-unit checksum (which
    covers the parsed body) is verified separately.  Units that retain
    ``body_text`` or ``body_base64`` have their SHA recomputed exactly.
    """
    body_sha = unit.get('body_sha256')
    if not isinstance(body_sha, str) or not _SHA256.fullmatch(body_sha):
        _fail('response-body-sha-missing')
    text = unit.get('body_text')
    encoded = unit.get('body_base64')
    body = unit.get('body')
    if isinstance(text, str) and text:
        if _sha256_text(text) != body_sha:
            _fail('response-body-sha-mismatch')
        return
    if isinstance(encoded, str) and encoded:
        try:
            decoded = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as exc:
            raise CorroborationError('response-body-base64-invalid') from exc
        if _sha256_bytes(decoded) != body_sha:
            _fail('response-body-sha-mismatch')
        return
    if body is None:
        _fail('response-body-missing')
    source_sha = unit.get('source_body_sha256')
    if not isinstance(source_sha, str) or source_sha != body_sha:
        _fail('response-body-sha-unverifiable')


def _verify_unit_structure(unit, request_id):
    _require(isinstance(unit, dict), 'response-unit-not-object')
    _require(unit.get('kind') == RESPONSE_UNIT_KIND,
             'response-unit-kind-invalid')
    _require(unit.get('schema_version') == acquisition.UNIT_SCHEMA,
             'response-unit-schema-unsupported')
    _require(unit.get('request_id') == request_id,
             'response-unit-request-id-mismatch')
    try:
        checksum = acquisition.unit_checksum(unit)
    except (TypeError, ValueError) as exc:
        raise CorroborationError('response-unit-unchecksummed') from exc
    _require(unit.get('checksum') == checksum,
             'response-unit-checksum-mismatch')
    _assert_unit_metadata_label_free(unit)
    lookups = unit.get('lookups')
    _require(isinstance(lookups, list) and lookups,
             'response-unit-lookups-missing')
    for index, lookup in enumerate(lookups):
        _require(isinstance(lookup, dict),
                 f'response-unit-lookup-not-object:{index}')
        _require(isinstance(lookup.get('paper_id'), str)
                 and lookup['paper_id'].strip(),
                 f'response-unit-lookup-paper-id-missing:{index}')
        _require(isinstance(lookup.get('kind'), str)
                 and lookup['kind'].strip(),
                 f'response-unit-lookup-kind-missing:{index}')
        _require('lookup' in lookup,
                 f'response-unit-lookup-value-missing:{index}')


def _url_parts(url):
    if not isinstance(url, str) or not url:
        return None
    try:
        return urlsplit(url)
    except ValueError:
        return None


def _verify_provider_url(unit, provider):
    parts = _url_parts(unit.get('url'))
    _require(parts is not None, 'response-unit-url-invalid')
    _require(parts.scheme == 'https' and parts.hostname == provider['host'],
             'response-unit-url-provider-mismatch')
    _require(parts.username is None and parts.password is None,
             'response-unit-url-credentials')
    _require(parts.port is None, 'response-unit-url-port')


def _support_problem(unit):
    """Return a skip reason for a structurally valid but unusable unit."""
    status = unit.get('status')
    if status != 200:
        return f'response-unit-status-{status}'
    if unit.get('transport_error'):
        return 'response-unit-transport-error'
    if unit.get('parse_error'):
        return f'response-unit-parse-error:{unit["parse_error"]}'
    if unit.get('redacted') is not False:
        return 'response-unit-redacted'
    source = unit.get('source')
    kind = unit.get('source_kind')
    if source == OPENALEX_SOURCE:
        provider = {'host': acquisition.OPENALEX_HOST, 'method': 'GET'}
        if kind not in OPENALEX_KINDS:
            return f'response-unit-kind-unsupported:{kind}'
        if unit.get('method') != provider['method']:
            return 'response-unit-method-mismatch'
    elif source == S2_SOURCE:
        provider = {'host': acquisition.S2_HOST, 'method': 'POST'}
        if kind not in S2_KINDS:
            return f'response-unit-kind-unsupported:{kind}'
        if unit.get('method') != provider['method']:
            return 'response-unit-method-mismatch'
    else:
        return f'response-unit-provider-unsupported:{source}'
    try:
        _verify_provider_url(unit, provider)
    except CorroborationError as exc:
        return str(exc)
    try:
        _verify_body_sha(unit)
    except CorroborationError as exc:
        return str(exc)
    return None


def _load_unit_info(acquisition_dir, relative, *, allow_foreign=False):
    path = _response_path(acquisition_dir, relative)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CorroborationError('response-file-unreadable') from exc
    unit = _load_json_bytes(data, 'response-unit')
    if not isinstance(unit, dict):
        _fail('response-unit-not-object')
    if unit.get('kind') != RESPONSE_UNIT_KIND:
        if not allow_foreign:
            _fail('response-unit-kind-invalid')
        return {
            'acquisition_dir': Path(acquisition_dir),
            'path': path,
            'relative': f'responses/{path.name}',
            'bytes': data,
            'file_sha256': _sha256_bytes(data),
            'unit': unit,
            'source': unit.get('source'),
            'source_kind': unit.get('source_kind'),
            'problem': 'response-unit-kind-unsupported',
            'foreign': True,
        }
    _verify_unit_structure(unit, path.stem)
    return {
        'acquisition_dir': Path(acquisition_dir),
        'path': path,
        'relative': f'responses/{path.name}',
        'bytes': data,
        'file_sha256': _sha256_bytes(data),
        'unit': unit,
        'source': unit.get('source'),
        'source_kind': unit.get('source_kind'),
        'problem': _support_problem(unit),
        'foreign': False,
    }


def _scan_acquisitions(directories):
    units = []
    skipped = Counter()
    files = {}
    duplicated = 0
    directory_stats = []
    seen = {}
    for directory in directories:
        directory = Path(directory)
        responses = directory / 'responses'
        if not responses.is_dir():
            raise CorroborationError(
                f'acquisition-has-no-response-directory:{_display(directory)}')
        paths = sorted(responses.glob('*.json'))
        if not paths:
            raise CorroborationError(
                f'acquisition-has-no-response-units:{_display(directory)}')
        local_units = 0
        local_skipped = Counter()
        for path in paths:
            relative = f'responses/{path.name}'
            info = _load_unit_info(directory, relative, allow_foreign=True)
            if info.get('foreign'):
                skipped[info['problem']] += 1
                local_skipped[info['problem']] += 1
                files[relative] = info['file_sha256']
                continue
            request_id = info['unit']['request_id']
            previous = seen.get(request_id)
            if previous is not None:
                if (previous['file_sha256'] != info['file_sha256']
                        or previous['bytes'] != info['bytes']):
                    raise CorroborationError('conflicting-response-units')
                duplicated += 1
                skipped['duplicate-response-unit'] += 1
                local_skipped['duplicate-response-unit'] += 1
                continue
            seen[request_id] = info
            units.append(info)
            files[info['relative']] = info['file_sha256']
            local_units += 1
            if info['problem'] is not None:
                skipped[info['problem']] += 1
                local_skipped[info['problem']] += 1
        directory_stats.append({
            'path': _display(directory),
            'response_units': local_units,
            'skipped': dict(sorted(local_skipped.items())),
        })
    return {
        'units': units,
        'skipped': skipped,
        'files': files,
        'duplicated': duplicated,
        'directories': directory_stats,
    }


def _index_units_by_paper(units):
    index = defaultdict(list)
    for info in units:
        paper_ids = {
            str(lookup.get('paper_id'))
            for lookup in (info['unit'].get('lookups') or [])
            if isinstance(lookup, dict) and lookup.get('paper_id') is not None}
        for paper_id in paper_ids:
            index[paper_id].append(info)
    return index


def _entries_by_lookup(unit):
    table = defaultdict(list)
    for lookup, work, error, truncated in acquisition.results_for_unit(unit):
        table[id(lookup)].append((lookup, work, error, truncated))
    return table


def _s2_identifier(lookup):
    kind = lookup.get('kind')
    value = lookup.get('lookup')
    if not isinstance(value, str) or not value:
        return None
    if kind == 's2-paperhash':
        return value
    if kind == 's2-doi':
        return f'DOI:{value}'
    return None


def _verify_s2_batch_binding(unit):
    fields = unit.get('request_fields')
    if (not isinstance(fields, list)
            or any(not isinstance(field, str) for field in fields)
            or not REQUIRED_S2_FIELDS <= set(fields)):
        return 's2-request-fields-incomplete'
    try:
        body = acquisition._unit_body(unit)
    except Exception:  # pragma: no cover - defensive fail-closed guard
        return 's2-body-invalid'
    request_body = unit.get('request_body')
    meta = unit.get('query_meta')
    ids = request_body.get('ids') if isinstance(request_body, dict) else None
    query_ids = meta.get('ids') if isinstance(meta, dict) else None
    lookups = unit.get('lookups')
    if (not isinstance(body, list) or not isinstance(ids, list)
            or not isinstance(query_ids, list) or not isinstance(lookups, list)):
        return 's2-batch-shape-invalid'
    if not (len(body) == len(ids) == len(query_ids) == len(lookups)):
        return 's2-batch-length-mismatch'
    if list(query_ids) != list(ids):
        return 's2-query-meta-mismatch'
    for index, lookup in enumerate(lookups):
        identifier = _s2_identifier(lookup)
        if identifier is None:
            return 's2-lookup-kind-unsupported'
        if ids[index] != identifier:
            return 's2-lookup-binding-mismatch'
    return None


def _s2_supports(paper, units):
    paper_id = _paper_id(paper)
    expected = acquisition._paper_s2_hash(paper)
    if expected is None or not _S2_LOOKUP_TOKEN.fullmatch(expected):
        _fail('no-original-s2-paperhash')
    supports = []
    unavailable = Counter()
    for info in units:
        if info['problem'] is not None:
            continue
        if (info['source'] != S2_SOURCE
                or info['source_kind'] not in S2_KINDS):
            continue
        unit = info['unit']
        binding = _verify_s2_batch_binding(unit)
        if binding is not None:
            raise CorroborationError(binding)
        lookups = [lookup for lookup in unit['lookups']
                   if str(lookup.get('paper_id')) == paper_id
                   and lookup.get('kind') == 's2-paperhash']
        if not lookups:
            continue
        table = _entries_by_lookup(unit)
        for lookup in lookups:
            value = lookup.get('lookup')
            if not isinstance(value, str) or value.casefold() != expected:
                _fail('s2-paperhash-lookup-conflict')
            entries = table.get(id(lookup), [])
            if not entries:
                _fail('s2-lookup-binding-missing')
            for _, work, error, _ in entries:
                if error is not None:
                    unavailable[error] += 1
                    continue
                if work is None:
                    unavailable['s2-work-not-found'] += 1
                    continue
                if not isinstance(work, dict):
                    _fail('s2-work-not-object')
                candidate = acquisition._candidate_from_s2(work)
                if not isinstance(candidate, dict) or not candidate.get(
                        'work_id'):
                    _fail('s2-candidate-invalid')
                returned = str(candidate['work_id']).casefold()
                if returned != expected:
                    _fail('s2-returned-paper-id-mismatch')
                title = _normalized_title(candidate.get('title'))
                if title is None or title != _normalized_title(
                        paper.get('title')):
                    _fail('s2-canonical-title-mismatch')
                if (_integer_year(candidate.get('year'))
                        != _integer_year(paper.get('year'))):
                    _fail('s2-canonical-year-mismatch')
                doi = _valid_doi(candidate.get('doi'))
                if doi is None:
                    _fail('s2-canonical-doi-missing')
                authors = [name for name in candidate.get('authors') or ()
                           if isinstance(name, str) and normalize_name(name)]
                if not authors:
                    _fail('s2-canonical-authors-missing')
                supports.append({
                    'info': info,
                    'lookup': lookup,
                    'work': work,
                    'candidate': candidate,
                    'doi': doi,
                    'authors': authors,
                })
    if not supports:
        reason = sorted(unavailable)[0] if unavailable else 'no-s2-support'
        raise CorroborationError(f's2-response-unavailable:{reason}')
    signatures = {_s2_signature(support['candidate'])
                  for support in supports}
    if len(signatures) > 1:
        raise CorroborationError('conflicting-s2-canonical-work')
    supports.sort(key=lambda support: _support_key(support['info'],
                                                   support['lookup']))
    return supports


def _support_key(info, lookup):
    return (info['relative'], str(lookup.get('kind')),
            str(lookup.get('lookup')), info['file_sha256'])


def _s2_signature(candidate):
    return acquisition.canonical({
        'work_id': str(candidate.get('work_id', '')).casefold(),
        'title': candidate.get('title'),
        'year': candidate.get('year'),
        'doi': candidate.get('doi'),
        'authors': list(candidate.get('authors') or ()),
    })


def _candidate_signature(candidate):
    return acquisition.canonical({
        'work_id': candidate.get('work_id'),
        'title': candidate.get('title'),
        'year': candidate.get('year'),
        'doi': candidate.get('doi'),
        'authors': list(candidate.get('authors') or ()),
        'source_names': list(candidate.get('source_names') or ()),
        'type': candidate.get('type'),
        'abstract_inverted_index': candidate.get('abstract_inverted_index'),
    })


def _candidate_projection(candidate):
    projection = {key: candidate.get(key) for key in CANDIDATE_KEYS}
    work_id = acquisition.normalize_openalex_work_id(candidate.get('work_id'))
    if work_id is not None:
        projection['work_id'] = work_id
    return projection


def _openalex_binding(paper, unit, lookup, config):
    kind = lookup.get('kind')
    value = lookup.get('lookup')
    if not isinstance(value, str) or not value:
        return 'openalex-lookup-value-missing'
    meta = unit.get('query_meta')
    meta = meta if isinstance(meta, dict) else {}
    parts = _url_parts(unit.get('url'))
    if parts is None:
        return 'openalex-url-invalid'
    if kind == 'openalex-doi':
        normalized = _valid_doi(value)
        if normalized is None:
            return 'openalex-doi-lookup-invalid'
        if meta.get('doi') != normalized:
            return 'openalex-doi-query-mismatch'
        prefix = '/works/doi:'
        path = unquote(parts.path)
        if not path.startswith(prefix):
            return 'openalex-doi-url-mismatch'
        requested = _valid_doi(path[len(prefix):])
        if requested != normalized:
            return 'openalex-doi-url-mismatch'
        return None
    if kind == 'openalex-work-id':
        requested = acquisition.normalize_openalex_work_id(value)
        if requested is None or requested != value:
            return 'openalex-work-id-lookup-invalid'
        work_ids = meta.get('work_ids')
        if not isinstance(work_ids, list) or requested not in work_ids:
            return 'openalex-work-id-query-mismatch'
        filters = parse_qs(parts.query).get('filter') or []
        found = False
        for item in filters:
            if not item.startswith('ids.openalex:'):
                continue
            requested_values = [part for part in
                                item[len('ids.openalex:'):].split('|') if part]
            if requested in requested_values:
                found = True
                break
        if not found:
            return 'openalex-work-id-url-mismatch'
        hint = lookup.get('hint')
        if isinstance(hint, dict):
            if hint.get('work_id') != requested:
                return 'openalex-work-id-hint-mismatch'
            title_sha = hint.get('query_title_sha256')
            if title_sha is not None and title_sha != acquisition.sha256_text(
                    ' '.join(str(paper.get('title', '')).split())):
                return 'openalex-work-id-hint-title-mismatch'
        return None
    if kind in ('openalex-title-year', 'openalex-title'):
        if not acquisition._stored_lookup_matches(paper, lookup, unit):
            return 'openalex-title-query-mismatch'
        try:
            routes = plan_routes(acquisition.six_fields(paper), config)
        except (EnrichmentError, KeyError, TypeError) as exc:
            raise CorroborationError('openalex-title-plan-failed') from exc
        index = 1 if kind == 'openalex-title-year' else 2
        query = routes[index].get('query') if index < len(routes) else None
        if not isinstance(query, dict):
            return 'openalex-title-query-unavailable'
        if query.get('query_key') != value:
            return 'openalex-title-lookup-mismatch'
        if query.get('url') != unit.get('url'):
            return 'openalex-title-url-mismatch'
        return None
    return 'openalex-lookup-kind-unsupported'


def _openalex_candidates_for_unit(paper, info, config):
    """Return one unit's bound OpenAlex candidates, or ``None`` if unrelated."""
    paper_id = _paper_id(paper)
    unit = info['unit']
    lookups = [lookup for lookup in unit['lookups']
               if str(lookup.get('paper_id')) == paper_id]
    if not lookups:
        return None
    fields = unit.get('request_fields')
    if (not isinstance(fields, list)
            or any(not isinstance(field, str) for field in fields)
            or not REQUIRED_OA_FIELDS <= set(fields)):
        raise CorroborationError('openalex-request-fields-incomplete')
    table = _entries_by_lookup(unit)
    candidates = {}
    routes = []
    supports = defaultdict(list)
    for lookup in lookups:
        kind = lookup.get('kind')
        if kind not in OPENALEX_KINDS:
            raise CorroborationError('openalex-lookup-kind-unsupported')
        binding = _openalex_binding(paper, unit, lookup, config)
        if binding is not None:
            raise CorroborationError(binding)
        entries = table.get(id(lookup), [])
        if not entries:
            if kind in ('openalex-title-year', 'openalex-title'):
                routes.append({'route': kind, 'truncated': False})
                continue
            raise CorroborationError('openalex-lookup-binding-missing')
        for _, work, error, truncated in entries:
            routes.append({'route': kind, 'truncated': bool(truncated)})
            if error is not None:
                if error == 'not-found':
                    continue
                if error in ('requested-work-id-not-returned',):
                    continue
                if error == 'duplicate-work-id-conflict':
                    raise CorroborationError('openalex-work-id-conflict')
                if error == 'invalid-requested-work-id':
                    raise CorroborationError('openalex-work-id-invalid')
                raise CorroborationError(f'openalex-response-error:{error}')
            if work is None:
                continue
            if not isinstance(work, dict):
                raise CorroborationError('openalex-work-not-object')
            try:
                candidate = candidate_from_work(work)
            except Exception as exc:
                raise CorroborationError(
                    'openalex-work-candidate-invalid') from exc
            work_id = acquisition.normalize_openalex_work_id(
                candidate.get('work_id'))
            if work_id is None:
                raise CorroborationError('openalex-work-id-invalid')
            candidate = dict(candidate)
            candidate['work_id'] = work_id
            existing = candidates.get(work_id)
            if existing is not None:
                if _candidate_signature(existing) != _candidate_signature(
                        candidate):
                    raise CorroborationError('conflicting-openalex-work')
                existing_routes = set(existing.get('routes') or ())
                existing['routes'] = sorted(existing_routes | {kind})
            else:
                candidate['routes'] = [kind]
                candidates[work_id] = candidate
            supports[work_id].append({'info': info, 'lookup': lookup,
                                      'work': work})
    if not routes:
        routes = [{'route': lookup.get('kind'), 'truncated': False}
                  for lookup in lookups]
    unique_routes = []
    seen = set()
    for route in routes:
        key = (route['route'], route['truncated'])
        if key in seen:
            continue
        seen.add(key)
        unique_routes.append(route)
    return {
        'candidates': list(candidates.values()),
        'candidates_by_id': candidates,
        'supports': supports,
        'routes': unique_routes,
    }


def _author_comparison(original_authors, canonical_authors):
    expected = [name for name in split_authors(original_authors or '')
                if name]
    actual = []
    for name in canonical_authors or ():
        normalized = normalize_name(name) if isinstance(name, str) else ''
        if normalized:
            actual.append(normalized)
    overlap = sorted(set(expected) & set(actual))
    if not expected or not actual:
        status = 'missing'
    elif overlap:
        status = 'match'
    else:
        status = 'contradiction'
    exact = bool(expected) and len(expected) == len(set(expected)) \
        and set(expected) == set(actual) and len(expected) == len(actual)
    return {
        'status': status,
        'input_count': len(expected),
        'canonical_count': len(actual),
        'overlap': overlap,
        'exact_set_match': exact,
        'input_incomplete': bool(expected) and set(expected) < set(actual),
        'input_authors': sorted(set(expected)),
        'canonical_authors': sorted(set(actual)),
    }


def _version_conflict(paper, canonical_doi, candidates):
    original_title = _normalized_title(paper.get('title'))
    original_year = _integer_year(paper.get('year'))
    canonical_ids = set()
    for candidate in candidates:
        doi = _valid_doi(candidate.get('doi'))
        if candidate.get('doi') is not None and doi is None:
            return 'openalex-candidate-doi-invalid'
        same_title = _normalized_title(candidate.get('title')) == original_title
        if same_title:
            if doi != canonical_doi:
                return 'source-title-doi-version-conflict'
            if _integer_year(candidate.get('year')) != original_year:
                return 'source-title-year-version-conflict'
            work_id = acquisition.normalize_openalex_work_id(
                candidate.get('work_id'))
            if work_id is not None:
                canonical_ids.add(work_id)
        if doi == canonical_doi and not same_title:
            return 'source-doi-title-conflict'
    if len(canonical_ids) > 1:
        return 'ambiguous-openalex-identity'
    return None


def _unit_proof(paper, s2_support, unit_result, config):
    canonical_doi = s2_support['doi']
    candidates = unit_result['candidates']
    if not candidates:
        return None, 'no-openalex-candidate'
    conflict = _version_conflict(paper, canonical_doi, candidates)
    if conflict is not None:
        return None, conflict
    matching_paper = acquisition.six_fields(paper)
    matching_paper['authors'] = '; '.join(s2_support['authors'])
    matching_paper['doi'] = canonical_doi
    try:
        decision = evaluate_candidates(
            matching_paper, candidates, unit_result['routes'], config)
    except Exception as exc:
        return None, f'openalex-matcher-error:{type(exc).__name__}'
    if decision.get('match_status') == 'ambiguous':
        return None, 'ambiguous-openalex-identity'
    if decision.get('match_status') != 'confirmed':
        failure = decision.get('failure_reason') or decision.get('match_status')
        for item in decision.get('candidates') or ():
            if not isinstance(item, dict):
                continue
            candidate_evidence = item.get('evidence')
            if not isinstance(candidate_evidence, dict):
                continue
            specific = candidate_evidence.get('reason')
            if specific:
                failure = specific
                break
        return None, f'openalex-identity-not-confirmed:{failure}'
    evidence = decision.get('evidence')
    if not isinstance(evidence, dict):
        return None, 'openalex-evidence-missing'
    if decision.get('confidence_class') != 'confirmed-doi-title-year':
        return None, 'openalex-matcher-confidence-unsupported'
    if evidence.get('eligible') is not True:
        return None, 'openalex-identity-not-eligible'
    if evidence.get('contradiction') is not False:
        return None, 'openalex-identity-contradiction'
    if evidence.get('title_exact') is not True:
        return None, 'openalex-title-not-exact'
    if evidence.get('year_status') != 'exact':
        return None, 'openalex-year-not-exact'
    if evidence.get('doi_exact') is not True:
        return None, 'openalex-doi-not-exact'
    if evidence.get('author_status') != 'match':
        return None, 'openalex-canonical-authors-disagree'
    chosen_id = acquisition.normalize_openalex_work_id(
        decision.get('accepted_work_id'))
    if chosen_id is None:
        return None, 'openalex-accepted-work-id-invalid'
    candidate = unit_result['candidates_by_id'].get(chosen_id)
    if candidate is None:
        return None, 'openalex-accepted-work-missing'
    if _valid_doi(candidate.get('doi')) != canonical_doi:
        return None, 'openalex-chosen-doi-conflict'
    if _normalized_title(candidate.get('title')) != _normalized_title(
            paper.get('title')):
        return None, 'openalex-chosen-title-mismatch'
    if _integer_year(candidate.get('year')) != _integer_year(
            paper.get('year')):
        return None, 'openalex-chosen-year-mismatch'
    try:
        abstract, reason = acquisition._abstract_for(
            paper, candidate, {'source': OPENALEX_SOURCE}, config)
    except Exception as exc:
        return None, f'openalex-abstract-error:{type(exc).__name__}'
    if abstract is None:
        return None, reason or 'openalex-abstract-unusable'
    abstract = dict(abstract)
    abstract['source_field'] = 'abstract_inverted_index'
    original_author = _author_comparison(
        paper.get('authors', ''), s2_support['authors'])
    support_list = sorted(
        unit_result['supports'].get(chosen_id, []),
        key=lambda support: _support_key(support['info'], support['lookup']))
    if not support_list:
        return None, 'openalex-chosen-support-missing'
    chosen_support = support_list[0]
    recomputed = _evidence(
        paper, s2_support, candidate, evidence,
        decision.get('confidence_class'), original_author, canonical_doi)
    return {
        'candidate': _candidate_projection(candidate),
        'candidate_internal': candidate,
        'evidence': recomputed,
        'abstract': abstract,
        'matcher_evidence': evidence,
        'matcher_confidence_class': decision.get('confidence_class'),
        'support': chosen_support,
        'info': chosen_support['info'],
        'lookup': chosen_support['lookup'],
        'canonical_doi': canonical_doi,
    }, None


def _evidence(paper, s2_support, openalex_candidate, matcher_evidence,
              matcher_confidence, original_author, canonical_doi):
    del paper
    work_id = acquisition.normalize_openalex_work_id(
        openalex_candidate.get('work_id'))
    return {
        'confidence_class': CONFIDENCE,
        'eligible': True,
        'reason': None,
        'title_exact': True,
        'title_tokens': matcher_evidence.get('title_tokens'),
        'year_status': 'exact',
        'year_delta': 0,
        'venue_status': matcher_evidence.get('venue_status'),
        'venue_evidence': matcher_evidence.get('venue_evidence'),
        'author_status': matcher_evidence.get('author_status'),
        'author_evidence': matcher_evidence.get('author_evidence'),
        'author_basis': 'canonical-semantic-scholar-authors-vs-openalex',
        'canonical_author_status': matcher_evidence.get('author_status'),
        'canonical_author_evidence': matcher_evidence.get('author_evidence'),
        'doi_exact': True,
        'doi_conflict': False,
        'contradiction': False,
        'matcher_confidence_class': matcher_confidence,
        'original_author_status': original_author['status'],
        'original_author_evidence': original_author,
        'original_author_disagreement': (
            original_author['status'] == 'contradiction'),
        'canonical_doi': canonical_doi,
        'semantic_scholar_work_id': str(
            s2_support['candidate'].get('work_id')).casefold(),
        'openalex_work_id': work_id,
        'strict_rules': list(STRICT_RULES),
    }


def _s2_block(s2_support):
    info = s2_support['info']
    unit = info['unit']
    return {
        'response_file': info['relative'],
        'response_file_sha256': info['file_sha256'],
        'response_checksum': unit.get('checksum'),
        'response_body_sha256': unit.get('body_sha256'),
        'work_id': str(s2_support['candidate'].get('work_id')).casefold(),
    }


def _source_from_support(info, lookup):
    unit = info['unit']
    return {
        'source_id': OPENALEX_SOURCE,
        'provider': acquisition.SOURCE_DOCUMENTATION[OPENALEX_SOURCE][
            'provider'],
        'request_id': unit.get('request_id'),
        'response_file': info['relative'],
        'response_checksum': unit.get('checksum'),
        'response_body_sha256': unit.get('body_sha256'),
        'url': unit.get('url'),
        'http_status': unit.get('status'),
        'retrieved_at': unit.get('retrieved_at'),
        'access_mode': unit.get('access_mode'),
        'lookup_kind': lookup.get('kind'),
        'lookup_value': lookup.get('lookup'),
        'query_meta': acquisition._query_provenance(unit),
    }


def _record(paper, s2_support, proof):
    source = _source_from_support(proof['info'], proof['lookup'])
    corroboration = {
        'schema_version': CORROBORATION_SCHEMA_VERSION,
        's2': _s2_block(s2_support),
    }
    abstract = dict(proof['abstract'])
    record = {
        'schema_version': acquisition.ACCEPTED_SCHEMA,
        'kind': 'label-free recovered abstract',
        'paper': acquisition.six_fields(paper),
        'source': source,
        'identity': {
            'match_status': 'confirmed',
            'confidence_class': CONFIDENCE,
            'evidence': proof['evidence'],
            'strict_rules': list(STRICT_RULES),
            'candidate': proof['candidate'],
            'corroboration': corroboration,
        },
        'abstract': abstract,
        'license': acquisition.SOURCE_DOCUMENTATION[OPENALEX_SOURCE][
            'licensing'],
        'recovered_utc': _now(),
    }
    if DATASET_KEY in paper:
        record['paper'][DATASET_KEY] = paper[DATASET_KEY]
    try:
        acquisition._assert_no_label_fields(record, 'accepted-record')
    except acquisition.AcquisitionError as exc:
        raise CorroborationError(
            f'accepted-record-label-bearing:{exc}') from exc
    return record


def _build_record(paper, units, config):
    if not isinstance(paper, dict):
        raise CorroborationError('paper-not-object')
    paper_id = _paper_id(paper)
    if paper_id is None:
        raise CorroborationError('paper-id-missing')
    if acquisition._paper_s2_hash(paper) is None:
        raise CorroborationError('no-original-s2-paperhash')
    relevant = [info for info in units
                if any(str(lookup.get('paper_id')) == paper_id
                       for lookup in info['unit']['lookups'])]
    if not relevant:
        raise CorroborationError('no-cached-source-units')
    s2_supports = _s2_supports(paper, relevant)
    s2_support = s2_supports[0]
    if len({support['doi'] for support in s2_supports}) != 1:
        raise CorroborationError('conflicting-s2-canonical-work')
    canonical_doi = s2_support['doi']
    original_doi = _normalized_doi(paper.get('doi'))
    if original_doi['valid'] and original_doi['normalized'] != canonical_doi:
        raise CorroborationError('original-doi-conflict')

    unit_results = []
    for info in relevant:
        if info['problem'] is not None:
            continue
        if info['source'] != OPENALEX_SOURCE:
            continue
        result = _openalex_candidates_for_unit(paper, info, config)
        if result is None:
            continue
        unit_results.append((info, result))

    combined = {}
    for _, result in unit_results:
        for work_id, candidate in result['candidates_by_id'].items():
            existing = combined.get(work_id)
            if existing is None:
                combined[work_id] = candidate
            elif _candidate_signature(existing) != _candidate_signature(
                    candidate):
                raise CorroborationError('conflicting-openalex-work')
    conflict = _version_conflict(paper, canonical_doi,
                                 list(combined.values()))
    if conflict is not None:
        raise CorroborationError(conflict)

    proofs = []
    failures = []
    for info, result in unit_results:
        if not result['candidates']:
            continue
        proof, reason = _unit_proof(paper, s2_support, result, config)
        if reason is not None:
            if reason == 'ambiguous-openalex-identity':
                raise CorroborationError(reason)
            failures.append(reason)
            continue
        proofs.append(proof)
    if not proofs:
        if failures:
            raise CorroborationError(failures[0])
        raise CorroborationError('no-openalex-support')
    work_ids = {proof['candidate'].get('work_id') for proof in proofs}
    if len(work_ids) > 1:
        raise CorroborationError('ambiguous-openalex-source')
    signatures = {
        (_candidate_signature(proof['candidate_internal']),
         proof['abstract'].get('sha256')) for proof in proofs}
    if len(signatures) > 1:
        raise CorroborationError('conflicting-openalex-source')
    proofs.sort(key=lambda proof: _support_key(proof['info'],
                                               proof['lookup']))
    return _record(paper, s2_support, proofs[0])


def verify_record(record, paper, acquisition_dir, config):
    """Replay and verify one strict-tier accepted record from raw responses.

    Returns ``{'candidate', 'evidence', 'raw'}``.  Every proof failure raises
    :class:`CorroborationError`; declared record fields are never trusted.
    """
    try:
        return _verify_record(record, paper, acquisition_dir, config)
    except CorroborationError:
        raise
    except Exception as exc:  # fail closed on any unexpected helper failure
        raise CorroborationError(
            f'replay-error:{type(exc).__name__}:{exc}') from exc


def _verify_record(record, paper, acquisition_dir, config):
    if not isinstance(record, dict):
        _fail('record-not-object')
    if not isinstance(paper, dict):
        _fail('paper-not-object')
    if record.get('schema_version') != acquisition.ACCEPTED_SCHEMA:
        _fail('record-schema-unsupported')
    if record.get('kind') != 'label-free recovered abstract':
        _fail('record-kind-invalid')
    stored_paper = record.get('paper')
    if not isinstance(stored_paper, dict):
        _fail('record-paper-missing')
    for key in IDENTITY_KEYS:
        if stored_paper.get(key) != paper.get(key):
            _fail(f'paper-metadata-mismatch:{key}')
    if DATASET_KEY in stored_paper or DATASET_KEY in paper:
        if stored_paper.get(DATASET_KEY) != paper.get(DATASET_KEY):
            _fail('paper-metadata-mismatch:dataset')
    identity = record.get('identity')
    if not isinstance(identity, dict):
        _fail('identity-missing')
    if identity.get('match_status') != 'confirmed':
        _fail('identity-not-confirmed')
    if identity.get('confidence_class') != CONFIDENCE:
        _fail('identity-confidence-class-unsupported')
    candidate = identity.get('candidate')
    evidence = identity.get('evidence')
    if not isinstance(candidate, dict) or not isinstance(evidence, dict):
        _fail('identity-candidate-or-evidence-missing')
    corroboration = identity.get('corroboration')
    if not isinstance(corroboration, dict):
        _fail('identity-corroboration-missing')
    if set(corroboration) != {'schema_version', 's2'}:
        _fail('identity-corroboration-schema-invalid')
    if corroboration.get('schema_version') != CORROBORATION_SCHEMA_VERSION:
        _fail('identity-corroboration-schema-unsupported')
    s2_record = corroboration.get('s2')
    if not isinstance(s2_record, dict):
        _fail('identity-corroboration-s2-missing')
    if set(s2_record) != {
            'response_file', 'response_file_sha256', 'response_checksum',
            'response_body_sha256', 'work_id'}:
        _fail('identity-corroboration-s2-schema-invalid')
    if not all(isinstance(value, str) and value
               for value in s2_record.values()):
        _fail('identity-corroboration-s2-value-invalid')
    expected_hash = acquisition._paper_s2_hash(paper)
    if expected_hash is None or s2_record.get('work_id') != expected_hash:
        _fail('identity-corroboration-work-id-mismatch')

    s2_info = _load_unit_info(acquisition_dir,
                              s2_record.get('response_file'))
    if s2_info['problem'] is not None:
        _fail(s2_info['problem'])
    if s2_info['file_sha256'] != s2_record.get('response_file_sha256'):
        _fail('s2-response-file-sha-mismatch')
    s2_unit = s2_info['unit']
    if s2_unit.get('checksum') != s2_record.get('response_checksum'):
        _fail('s2-response-checksum-mismatch')
    if s2_unit.get('body_sha256') != s2_record.get('response_body_sha256'):
        _fail('s2-response-body-mismatch')
    s2_supports = _s2_supports(paper, [s2_info])
    s2_support = s2_supports[0]
    rebuilt_corroboration = {
        'schema_version': CORROBORATION_SCHEMA_VERSION,
        's2': _s2_block(s2_support),
    }
    if rebuilt_corroboration != corroboration:
        _fail('identity-corroboration-mismatch')

    source = record.get('source')
    if not isinstance(source, dict):
        _fail('source-missing')
    if source.get('source_id') != OPENALEX_SOURCE:
        _fail('source-provider-unsupported')
    if not isinstance(source.get('response_file'), str):
        _fail('source-response-file-missing')
    oa_info = _load_unit_info(acquisition_dir, source.get('response_file'))
    if oa_info['problem'] is not None:
        _fail(oa_info['problem'])
    unit = oa_info['unit']
    if source.get('request_id') != unit.get('request_id'):
        _fail('source-request-id-mismatch')
    if source.get('response_checksum') != unit.get('checksum'):
        _fail('source-response-checksum-mismatch')
    if source.get('response_body_sha256') != unit.get('body_sha256'):
        _fail('source-response-body-mismatch')
    if source.get('http_status') != 200:
        _fail('source-http-status-invalid')
    paper_lookups = [lookup for lookup in unit.get('lookups', [])
                     if str(lookup.get('paper_id')) == _paper_id(paper)]
    if not paper_lookups:
        _fail('source-response-not-for-paper')
    if not any(lookup.get('kind') == source.get('lookup_kind')
               and lookup.get('lookup') == source.get('lookup_value')
               for lookup in paper_lookups):
        _fail('source-lookup-binding-mismatch')

    oa_result = _openalex_candidates_for_unit(paper, oa_info, config)
    if oa_result is None:
        _fail('source-response-not-for-paper')
    proof, reason = _unit_proof(
        paper, s2_support, oa_result, config)
    if reason is not None:
        _fail(reason)
    rebuilt_source = _source_from_support(proof['info'], proof['lookup'])
    comparable_source = {key: value for key, value in source.items()
                         if key != 'response_file_sha256'}
    if comparable_source != rebuilt_source:
        _fail('source-binding-mismatch')
    recorded_file_sha = source.get('response_file_sha256')
    if (recorded_file_sha is not None
            and recorded_file_sha != oa_info['file_sha256']):
        _fail('source-response-file-sha-mismatch')
    if proof['candidate'] != candidate:
        _fail('identity-candidate-mismatch')
    if proof['evidence'] != evidence:
        _fail('identity-evidence-mismatch')
    abstract = record.get('abstract')
    if not isinstance(abstract, dict):
        _fail('abstract-missing')
    if proof['abstract'] != abstract:
        _fail('abstract-mismatch')
    raw = {
        'openalex': {
            'response_file': proof['info']['relative'],
            'response_file_sha256': proof['info']['file_sha256'],
            'response_checksum': unit.get('checksum'),
            'response_body_sha256': unit.get('body_sha256'),
            'request_id': unit.get('request_id'),
            'lookup_kind': proof['lookup'].get('kind'),
            'lookup_value': proof['lookup'].get('lookup'),
            'work_id': proof['candidate'].get('work_id'),
            'url': unit.get('url'),
            'retrieved_at': unit.get('retrieved_at'),
        },
        's2': {
            'response_file': s2_info['relative'],
            'response_file_sha256': s2_info['file_sha256'],
            'response_checksum': s2_unit.get('checksum'),
            'response_body_sha256': s2_unit.get('body_sha256'),
            'request_id': s2_unit.get('request_id'),
            'lookup_kind': 's2-paperhash',
            'lookup_value': expected_hash,
            'work_id': expected_hash,
            'url': s2_unit.get('url'),
            'retrieved_at': s2_unit.get('retrieved_at'),
        },
    }
    return {
        'candidate': proof['candidate'],
        'evidence': proof['evidence'],
        'raw': raw,
    }


def _read_metadata_csv(path, dataset):
    try:
        text = Path(path).read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as exc:
        raise CorroborationError(
            f'dataset-unreadable:{_display(path)}') from exc
    try:
        reader = csv.reader(io.StringIO(text, newline=''), strict=True)
        header = next(reader, None)
        if header is None:
            raise CorroborationError('dataset-header-missing')
        if len(header) != len(set(header)):
            raise CorroborationError('dataset-header-duplicate')
        missing = [key for key in IDENTITY_KEYS if key not in header]
        if missing:
            raise CorroborationError(
                f'dataset-header-missing-columns:{missing}')
        indexes = {key: header.index(key) for key in IDENTITY_KEYS}
        papers = {}
        for row in reader:
            if len(row) != len(header):
                raise CorroborationError(
                    f'dataset-row-width-invalid:{reader.line_num}')
            values = {key: row[index] for key, index in indexes.items()}
            paper_id = values['id']
            if not paper_id.strip():
                raise CorroborationError(
                    f'dataset-id-empty:{reader.line_num}')
            if (paper_id in ('.', '..') or not re.fullmatch(
                    r'[A-Za-z0-9._-]{1,200}', paper_id)):
                raise CorroborationError(
                    f'dataset-id-unsafe:{paper_id}')
            if paper_id in papers:
                raise CorroborationError(
                    f'dataset-id-duplicate:{paper_id}')
            for field in ('title', 'venue'):
                if not values[field].strip():
                    raise CorroborationError(
                        f'dataset-{field}-empty:{paper_id}')
            if not _INTEGER.fullmatch(values['year']):
                raise CorroborationError(
                    f'dataset-year-invalid:{paper_id}')
            papers[paper_id] = {
                'id': paper_id,
                'title': values['title'],
                'venue': values['venue'],
                'year': int(values['year']),
                'authors': values['authors'] if values['authors'].strip()
                else '',
                'doi': values['doi'],
                DATASET_KEY: dataset,
            }
    except csv.Error as exc:
        raise CorroborationError(
            f'dataset-csv-invalid:{_display(path)}') from exc
    if not papers:
        raise CorroborationError(f'dataset-empty:{_display(path)}')
    return papers


def _load_base_corpus(path, by_id):
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise CorroborationError('base-corpus-unreadable') from exc
    sha256 = _sha256_bytes(data)
    document = _load_json_bytes(data, 'base-corpus')
    if not isinstance(document, dict):
        raise CorroborationError('base-corpus-not-object')
    if document.get('schema_version') != 1:
        raise CorroborationError('base-corpus-schema-unsupported')
    if document.get('kind') != 'reading-priority-metadata-corpus':
        raise CorroborationError('base-corpus-kind-unsupported')
    rows = document.get('papers')
    if not isinstance(rows, list):
        raise CorroborationError('base-corpus-papers-missing')
    covered = set()
    seen = set()
    index = {'work': defaultdict(list), 'exact': defaultdict(list),
             'whitespace': defaultdict(list)}
    for row in rows:
        if not isinstance(row, dict):
            raise CorroborationError('base-corpus-paper-not-object')
        paper_id = str(row.get('id'))
        if paper_id in seen:
            raise CorroborationError(
                f'base-corpus-duplicate-id:{paper_id}')
        seen.add(paper_id)
        current = by_id.get(paper_id)
        if current is None:
            raise CorroborationError(
                f'base-corpus-stale-id:{paper_id}')
        for key in IDENTITY_KEYS:
            if row.get(key) != current.get(key):
                raise CorroborationError(
                    f'base-corpus-metadata-mismatch:{paper_id}:{key}')
        if DATASET_KEY in row and row.get(DATASET_KEY) != current.get(
                DATASET_KEY):
            raise CorroborationError(
                f'base-corpus-metadata-mismatch:{paper_id}:dataset')
        title = _normalized_title(row.get('title')) or ''
        abstract = row.get('abstract')
        if isinstance(abstract, str) and abstract.strip():
            covered.add(paper_id)
            exact = exact_fingerprint(abstract)
            whitespace = whitespace_fingerprint(abstract)
            recorded = row.get('abstract_sha256')
            if recorded is not None and recorded != exact:
                raise CorroborationError(
                    f'base-corpus-abstract-sha-mismatch:{paper_id}')
            index['exact'][exact].append((title, paper_id))
            index['whitespace'][whitespace].append((title, paper_id))
        provenance = row.get('abstract_provenance')
        if isinstance(provenance, dict):
            identity = provenance.get('identity')
            if isinstance(identity, dict):
                candidate = identity.get('candidate')
                if isinstance(candidate, dict):
                    work_id = acquisition.normalize_openalex_work_id(
                        candidate.get('work_id'))
                    if work_id is not None:
                        index['work'][work_id].append((title, paper_id))
                matched = acquisition.normalize_openalex_work_id(
                    identity.get('matched_work_id'))
                if matched is not None:
                    index['work'][matched].append((title, paper_id))
    return {
        'sha256': sha256,
        'papers': len(rows),
        'covered': covered,
        'index': {name: dict(table) for name, table in index.items()},
    }


def _reuse_conflict(index, title, paper_id, work_id, exact, whitespace):
    checks = (
        ('work', work_id, 'cross-title-work-reuse'),
        ('exact', exact, 'cross-title-abstract-reuse'),
        ('whitespace', whitespace, 'cross-title-whitespace-reuse'),
    )
    for name, key, reason in checks:
        if not key:
            continue
        for other_title, other_id in index[name].get(key, ()):  # type: ignore[union-attr]
            if other_title != title:
                return {'reason': reason,
                        'related_ids': sorted([other_id, paper_id])}
    return None


def _add_reuse(index, title, paper_id, work_id, exact, whitespace):
    for name, key in (('work', work_id), ('exact', exact),
                      ('whitespace', whitespace)):
        if key:
            index[name].setdefault(key, []).append((title, paper_id))


def _bounded(items, limit):
    items = list(items)
    return items[:limit], len(items) > limit


def _write_exclusive_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.tmp-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise CorroborationError(
                f'refusing-to-overwrite:{_display(path)}') from exc
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _json_bytes(document):
    return (json.dumps(document, indent=2, sort_keys=True,
                       ensure_ascii=False) + '\n').encode('utf-8')


def _check_output(out, acquisitions):
    out = Path(out)
    resolved = out.resolve()
    if out.exists():
        if not out.is_dir():
            raise CorroborationError('output-not-directory')
        for name in ('accepted', 'responses'):
            directory = out / name
            if directory.exists():
                if not directory.is_dir():
                    raise CorroborationError(f'output-{name}-not-directory')
                if any(directory.iterdir()):
                    raise CorroborationError(
                        f'output-{name}-already-populated')
        if (out / 'summary.json').exists():
            raise CorroborationError('output-summary-already-exists')
    for acquisition_dir in acquisitions:
        source = Path(acquisition_dir).resolve()
        if resolved == source or resolved.is_relative_to(source):
            raise CorroborationError('output-inside-input-acquisition')


def build(base_corpus, acquisitions, out, *, train=None, test=None,
          config_path=None, command=None):
    """Run the deterministic offline builder and write a new corpus slice."""
    base_corpus = Path(base_corpus)
    if isinstance(acquisitions, (str, Path)):
        acquisitions = [acquisitions]
    acquisitions = [Path(path) for path in acquisitions]
    if not acquisitions:
        raise CorroborationError('no-acquisition-directories')
    out = Path(out)
    train = Path(train) if train is not None else DEFAULT_TRAIN
    test = Path(test) if test is not None else DEFAULT_TEST
    config_path = (Path(config_path) if config_path is not None
                   else DEFAULT_CONFIG)
    if not base_corpus.is_file():
        raise CorroborationError(
            f'base-corpus-missing:{_display(base_corpus)}')
    for directory in acquisitions:
        if not directory.is_dir():
            raise CorroborationError(
                f'acquisition-missing:{_display(directory)}')
    try:
        config, config_sha256 = load_config(config_path)
    except (EnrichmentError, OSError) as exc:
        raise CorroborationError(f'config-invalid:{exc}') from exc
    train_papers = _read_metadata_csv(train, 'train')
    test_papers = _read_metadata_csv(test, 'test')
    overlap = set(train_papers) & set(test_papers)
    if overlap:
        raise CorroborationError(
            f'dataset-overlapping-ids:{sorted(overlap)[:10]}')
    by_id = {**train_papers, **test_papers}
    base = _load_base_corpus(base_corpus, by_id)
    _check_output(out, acquisitions)

    scan = _scan_acquisitions(acquisitions)
    index_by_paper = _index_units_by_paper(scan['units'])

    candidates = [
        paper for paper in by_id.values()
        if paper['id'] not in base['covered']]
    candidates.sort(key=lambda paper: (
        paper[DATASET_KEY], acquisition._id_key(paper['id'])))
    records = []
    rejections = []
    rejected_ids = set()
    for paper in candidates:
        try:
            record = _build_record(
                paper, index_by_paper.get(paper['id'], []), config)
        except CorroborationError as exc:
            rejected_ids.add(paper['id'])
            rejections.append({
                'id': paper['id'],
                'dataset': paper[DATASET_KEY],
                'venue': paper['venue'],
                'year': paper['year'],
                'reason': str(exc),
            })
            continue
        except Exception as exc:  # one malformed candidate never stops a build
            rejected_ids.add(paper['id'])
            rejections.append({
                'id': paper['id'],
                'dataset': paper[DATASET_KEY],
                'venue': paper['venue'],
                'year': paper['year'],
                'reason': f'internal-error:{type(exc).__name__}:{exc}',
            })
            continue
        records.append((paper, record))

    reuse = {
        name: {key: list(value) for key, value in table.items()}
        for name, table in base['index'].items()}
    accepted = []
    for paper, record in records:
        identity = record['identity']
        candidate = identity['candidate']
        abstract = record['abstract']
        title = _normalized_title(paper.get('title')) or ''
        conflict = _reuse_conflict(
            reuse, title, paper['id'], candidate.get('work_id'),
            abstract.get('sha256'), abstract.get('whitespace_sha256'))
        if conflict is not None:
            rejected_ids.add(paper['id'])
            rejections.append({
                'id': paper['id'],
                'dataset': paper[DATASET_KEY],
                'venue': paper['venue'],
                'year': paper['year'],
                'reason': conflict['reason'],
                'related_ids': conflict['related_ids'],
            })
            continue
        _add_reuse(
            reuse, title, paper['id'], candidate.get('work_id'),
            abstract.get('sha256'), abstract.get('whitespace_sha256'))
        accepted.append((paper, record))

    accepted.sort(key=lambda item: _paper_sort_key(item[0]))
    rejections.sort(key=lambda item: _paper_sort_key(item))
    copied = {}
    unit_by_relative = {info['relative']: info for info in scan['units']}
    for _, record in accepted:
        for relative in (
                record['source']['response_file'],
                record['identity']['corroboration']['s2']['response_file']):
            copied.setdefault(relative, None)
        bridge = ((record['source'].get('query_meta') or {}).get(
            'identifier_bridge') or {})
        relative = bridge.get('response_file')
        if isinstance(relative, str) and relative in unit_by_relative:
            copied.setdefault(relative, None)
    response_bytes = {}
    for relative in sorted(copied):
        info = unit_by_relative.get(relative)
        if info is None:
            raise CorroborationError(f'supporting-response-missing:{relative}')
        response_bytes[relative] = info

    for _, record in accepted:
        paper_id = record['paper']['id']
        _write_exclusive_bytes(
            out / 'accepted' / f'{paper_id}.json', _json_bytes(record))
    copied_hashes = {}
    for relative in sorted(response_bytes):
        info = response_bytes[relative]
        _write_exclusive_bytes(out / relative, info['bytes'])
        copied_hashes[relative] = info['file_sha256']
    for name in ('accepted', 'responses'):
        (out / name).mkdir(parents=True, exist_ok=True)

    accepted_by_dataset = Counter()
    accepted_by_venue = Counter()
    accepted_by_year = Counter()
    for paper, _ in accepted:
        accepted_by_dataset[paper[DATASET_KEY]] += 1
        accepted_by_venue[paper['venue']] += 1
        accepted_by_year[str(paper['year'])] += 1
    rejection_counts = Counter(row['reason'] for row in rejections)
    rejected_rows, rejected_truncated = _bounded(
        rejections, MAX_SUMMARY_REJECTIONS)
    skipped_rows, skipped_truncated = _bounded(
        sorted(scan['skipped'].items()), MAX_SUMMARY_SKIPPED)
    files_rows, files_truncated = _bounded(
        sorted(scan['files'].items()), MAX_SUMMARY_FILES)
    accepted_hashes = {}
    for _, record in accepted:
        accepted_hashes[record['paper']['id']] = _sha256_file(
            out / 'accepted' / f'{record["paper"]["id"]}.json')
    accepted_rows, accepted_truncated = _bounded(
        sorted(accepted_hashes.items()), MAX_SUMMARY_FILES)
    copied_rows, copied_truncated = _bounded(
        sorted(copied_hashes.items()), MAX_SUMMARY_FILES)
    helper_sha = _sha256_file(Path(__file__))
    summary = {
        'schema_version': SUMMARY_SCHEMA_VERSION,
        'kind': SUMMARY_KIND,
        'created_utc': _now(),
        'labels_used': False,
        'command': ({'argv': list(command), 'cwd': '.'}
                    if command is not None else None),
        'config': {
            'path': _display(config_path),
            'sha256': config_sha256,
        },
        'source_code': {
            'builder': {'path': _display(Path(__file__)),
                        'sha256': helper_sha},
            'acquisition_helper': {
                'path': _display(Path(acquisition.__file__)),
                'sha256': _sha256_file(Path(acquisition.__file__))},
        },
        'inputs': {
            'base_corpus': {
                'path': _display(base_corpus),
                'sha256': base['sha256'],
                'papers': base['papers'],
                'covered': len(base['covered']),
            },
            'train': {'path': _display(train), 'sha256': _sha256_file(train),
                      'papers': len(train_papers)},
            'test': {'path': _display(test), 'sha256': _sha256_file(test),
                     'papers': len(test_papers)},
            'acquisitions': scan['directories'],
            'response_files': dict(files_rows),
        },
        'counts': {
            'current_papers': len(by_id),
            'base_covered': len(base['covered']),
            'candidates': len(candidates),
            'accepted': len(accepted),
            'rejected': len(rejected_ids),
            'already_covered': len(by_id) - len(candidates),
            'scanned_response_units': len(scan['units']),
            'duplicate_response_units': scan['duplicated'],
            'skipped_response_units': sum(scan['skipped'].values()),
            'copied_response_units': len(copied_hashes),
        },
        'accepted_by_dataset': dict(sorted(accepted_by_dataset.items())),
        'accepted_by_venue': dict(sorted(accepted_by_venue.items())),
        'accepted_by_year': dict(sorted(accepted_by_year.items())),
        'accepted_files': dict(accepted_rows),
        'rejections': rejected_rows,
        'rejection_counts': dict(sorted(rejection_counts.items())),
        'skipped_response_units': dict(skipped_rows),
        'copied_response_files': dict(copied_rows),
        'bounded': {
            'rejections_recorded': len(rejected_rows),
            'rejections_total': len(rejections),
            'rejections_truncated': rejected_truncated,
            'skipped_recorded': len(skipped_rows),
            'skipped_total': sum(scan['skipped'].values()),
            'skipped_truncated': skipped_truncated,
            'files_recorded': len(files_rows),
            'files_total': len(scan['files']),
            'files_truncated': files_truncated,
            'accepted_recorded': len(accepted_rows),
            'accepted_total': len(accepted_hashes),
            'accepted_truncated': accepted_truncated,
            'copied_recorded': len(copied_rows),
            'copied_total': len(copied_hashes),
            'copied_truncated': copied_truncated,
        },
        'policy': {
            'network': 'none',
            'provider_calls': 'none',
            'source_text_mutation': 'none',
            'labels': ('never used; only the six metadata columns are '
                       'projected from the CSV'),
            'manual_id_list': 'not used; scanning only cached response units',
            'acceptance': (
                'exact original S2 paperhash plus bound OpenAlex response, '
                'exact canonical title/year, nonempty agreeing DOI, existing '
                'matcher confirmation from canonical source authors, and '
                'replayed raw checksums/file hashes'),
            'reuse_guard': (
                'work/text/whitespace reuse across different normalized '
                'titles is rejected against the frozen corpus and prior '
                'records'),
        },
    }
    _write_exclusive_bytes(out / 'summary.json', _json_bytes(summary))
    return summary


def _paper_sort_key(item):
    """Deterministic id sort used for records and rejections."""
    paper_id = str(item.get('id')) if isinstance(item, dict) else str(item)
    return (0, int(paper_id), paper_id) if paper_id.isdigit() else (
        1, 0, paper_id)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=('Strict offline two-source identity corroboration for '
                     'missing abstracts.'))
    parser.add_argument('--base-corpus', required=True,
                        help='frozen metadata corpus used for coverage and '
                             'cross-title reuse checks')
    parser.add_argument('--acquisition', action='append', required=True,
                        help='cached acquisition directory; repeatable')
    parser.add_argument('--out', required=True,
                        help='new output directory (never an input directory)')
    parser.add_argument('--train', default=str(DEFAULT_TRAIN),
                        help='training metadata CSV (default: dataset path)')
    parser.add_argument('--test', default=str(DEFAULT_TEST),
                        help='test metadata CSV (default: dataset path)')
    parser.add_argument('--config', default=str(DEFAULT_CONFIG),
                        help='frozen abstract-enrichment config')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    command = ['python', 'scripts/goal_metadata_corroboration.py',
               *(sys.argv[1:] if argv is None else argv)]
    try:
        summary = build(
            args.base_corpus, args.acquisition, args.out,
            train=args.train, test=args.test, config_path=args.config,
            command=command)
    except (CorroborationError, OSError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    print(json.dumps({
        'accepted_count': summary['counts']['accepted'],
        'rejected_count': summary['counts']['rejected'],
        'already_covered': summary['counts']['already_covered'],
        'copied_response_units': summary['counts'][
            'copied_response_units'],
        'summary': str(Path(args.out) / 'summary.json'),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
