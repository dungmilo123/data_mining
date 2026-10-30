#!/usr/bin/env python3
"""Bounded, label-free abstract recovery from documented public metadata APIs.

This tool consumes ``artifacts/goal3/metadata-audit.json`` and attempts to fill
only the pending metadata gap.  It never reads ratings, never writes labels,
never calls a paid classifier or full-text endpoint, and never modifies the
baseline snapshot/cache.

Sources (anonymous mode first)
------------------------------
* Semantic Scholar Academic Graph ``paper/batch`` (up to 500 ids/request) and
  ``paper/search`` (title/year metadata search).  Both request ``abstract``.
* OpenAlex ``works/doi:...`` singleton (free), the established
  ``title.search`` filter from ``abstract_enrichment.matching`` and, for the
  explicit ``work-id`` route, one ``filter=ids.openalex:W1|W2`` request for up
  to 100 validated cached work ids.  ``--openalex-route auto|title|work-id``
  controls which of those phases may issue new requests; cached units are
  always reused.

Every HTTP request, including failed requests, is written as an immutable
response unit under ``<out>/responses/``.  Re-running the tool reuses completed
units and never overwrites them.  Accepted abstracts are immutable per-paper
records under ``<out>/accepted/``; ``summary.json`` is derived evidence and may
be regenerated.

Usage
-----
    python scripts/goal_metadata_acquire.py \
        --input artifacts/goal3/metadata-audit.json \
        --out artifacts/goal3/metadata-acquisition \
        --limit 10

    python scripts/goal_metadata_acquire.py \
        --input artifacts/goal3/metadata-audit.json \
        --out artifacts/goal3/metadata-acquisition-workid \
        --provider openalex --openalex-route work-id \
        --references artifacts/goal3/references.json --limit 5
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import base64
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import ssl
import sys
import tempfile
import time
from urllib.parse import quote, urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from reading_priority.abstract_enrichment.abstracts import (  # noqa: E402
    exact_fingerprint, reconstruct, screen_content, token_count,
    whitespace_fingerprint)
from reading_priority.abstract_enrichment.config import (  # noqa: E402
    ADAPTER_VERSION, CONTENT_VERSION, MATCH_POLICY, protocol_defaults)
from reading_priority.abstract_enrichment.matching import (  # noqa: E402
    build_query, candidate_from_work, evaluate_candidates, normalize_doi,
    normalize_title, plan_routes)
from reading_priority.splits import fingerprint  # noqa: E402

ACQUISITION_VERSION = 'metadata-acquisition-v1'
UNIT_SCHEMA = 1
ACCEPTED_SCHEMA = 1
SUMMARY_SCHEMA = 1

S2_HOST = 'api.semanticscholar.org'
OPENALEX_HOST = 'api.openalex.org'
S2_BASE = f'https://{S2_HOST}/graph/v1'
OPENALEX_BASE = f'https://{OPENALEX_HOST}'

S2_BATCH_LIMIT = 500
S2_SEARCH_LIMIT = 100
S2_FIELDS = (
    'paperId', 'title', 'abstract', 'year', 'venue', 'authors',
    'externalIds', 'url', 'publicationVenue', 'publicationDate', 'journal',
    'corpusId',
)
S2_SEARCH_FIELDS = S2_FIELDS

# OpenAlex documents up to 100 OR values per filter and free singleton reads;
# list/filter requests are the cheap documented bulk route ($0.10/1,000).
OPENALEX_WORK_ID_LIMIT = 100
# New work-id responses also carry published metadata for the later typed
# graph.  They are preserved verbatim in raw units only; they never enter the
# identity candidate, matching rules or accepted identity fields.
OPENALEX_WORK_ID_EXTRA_FIELDS = ('topics', 'keywords', 'referenced_works')
OPENALEX_ROUTES = ('auto', 'title', 'work-id')
DEFAULT_REFERENCES_PATH = ROOT / 'artifacts' / 'goal3' / 'references.json'
WORK_ID_RE = re.compile(r'^W\d+$', re.IGNORECASE)

STORED_HEADERS = frozenset({
    'content-type', 'retry-after', 'x-ratelimit-limit',
    'x-ratelimit-remaining', 'x-ratelimit-reset', 'x-ratelimit-credits-used',
    'x-ratelimit-cost-usd', 'x-ratelimit-remaining-usd',
})

STOP_STATUSES = {
    401: 'http-401-auth',
    402: 'http-402-paywall',
    403: 'http-403-auth',
    429: 'http-429-rate-limit',
    451: 'http-451-legal',
}

# Documentation checked while implementing on 2026-10-29 (UTC).  The summaries
# are recorded so a reviewer can see the exact public contract this code relies
# on; the live pages remain authoritative.
SOURCE_DOCUMENTATION = {
    'semantic-scholar': {
        'provider': 'Semantic Scholar Academic Graph API',
        'base_url': S2_BASE,
        'retrieved_utc': '2026-10-29T19:45:56Z',
        'documents': {
            'swagger': {
                'url': f'{S2_BASE}/swagger.json',
                'sha256': '00d7302bcb07414971a0b483d332e57c01344e037ce878d5baab3c312df039ae',
                'role': ('paper/batch: up to 500 ids, fields query parameter, '
                         'abstract and externalIds documented; paper/search: '
                         'title query plus year, limit <= 100'),
            },
            'product': {
                'url': 'https://www.semanticscholar.org/product/api',
                'sha256': 'e44e94c49f3dee8af281fddfb7ee132609f55ebed7d97ef574d6ba9a3307fb33',
                'role': ('anonymous access documented as a shared pool; '
                         'authenticated introductory rate is 1 RPS; API key '
                         'header is x-api-key'),
            },
            'license': {
                'url': 'https://www.semanticscholar.org/product/api/license',
                'sha256': 'f8928577a2cd80f8236e523b2ce0a30b507e729bb0148827342d1e67d2cac663',
                'role': ('API license last updated 2023-05-17; S2 Data are '
                         'separately governed by licenses such as CC BY-NC or '
                         'ODC-BY; third-party content may have separate terms'),
            },
        },
        'access': {
            'anonymous_allowed': True,
            'anonymous_rate_note': ('documented as 1000 requests/second shared '
                                    'among all unauthenticated users; this tool '
                                    'self-limits to at most 1 request/second'),
            'api_key_header': 'x-api-key',
            'api_key_env': 'SEMANTIC_SCHOLAR_API_KEY',
            'billing_activation': False,
        },
        'licensing': {
            'api_license_url': 'https://www.semanticscholar.org/product/api/license',
            'api_license_last_updated': '2023-05-17',
            'data_license_note': (
                'S2 Data are governed by the licenses that accompany them, '
                'such as CC BY-NC or ODC-BY; underlying third-party content may '
                'have separate terms.'),
            'attribution': ('Attribution to "Semantic Scholar" is required for '
                            'contributions from S2.'),
            'abstract_rights': (
                'Abstract text is not asserted to be CC0.  The provider '
                'documents that abstracts may be missing for legal reasons; '
                'redistribution rights are not established by this pipeline.'),
        },
    },
    'openalex': {
        'provider': 'OpenAlex',
        'base_url': OPENALEX_BASE,
        'retrieved_utc': '2026-10-29T19:48:52Z',
        'documents': {
            'authentication': {
                'url': 'https://help.openalex.org/api/authentication.md',
                'sha256': '81c95ac3a0c9083807e779486fe1c0774d68b8e0f14e342268e415ba08c1cb06',
                'role': ('anonymous 10 requests/second; API key 30 '
                         'requests/second; 429 for daily budget or per-second '
                         'limits'),
            },
            'get_single_entity': {
                'url': 'https://help.openalex.org/api/get-single-entities.md',
                'sha256': '1a80f1db8fc6360d64df1c46347c3adc6903113eeadd43f6c458d57377424d64',
                'role': 'GET /works/doi:<doi> singleton; free per call',
            },
            'pricing': {
                'url': 'https://help.openalex.org/access/pricing.md',
                'sha256': '732a1ebfea418f11b954f877acf63fbaed855cfc8045ae4a7aa9918cb3e89168',
                'role': ('OpenAlex data stated as CC0; anonymous daily budget '
                         '$0.10 and free-key daily budget $1'),
            },
            'example_costs': {
                'url': 'https://help.openalex.org/access/example-costs.md',
                'sha256': '3df3fbcffbb59a4edb8406530f84f895640f5d8f870b530c9e229fb22f0ccdad',
                'role': ('singleton free; list+filter $0.10 per 1,000 calls; '
                         'search $1 per 1,000 calls'),
            },
            'filtering': {
                'url': 'https://help.openalex.org/api/filtering.md',
                'sha256': 'ec1aa0c2cff5354e7a04b3952c12ffd2db571b24d8dfe68b1d3f84b0c0e9b3b7',
                'role': ('title.search filter syntax; up to 100 OR values per '
                         'filter; exact filter semantics'),
            },
            'errors': {
                'url': 'https://help.openalex.org/api/errors.md',
                'sha256': '430123acd5a36326002849cd04e07a2c3bd81500a35f72acbc2a9bce06ca5df2',
                'role': '429 / 403 error handling and retry limits',
            },
        },
        'access': {
            'anonymous_allowed': True,
            'anonymous_requests_per_second': 10,
            'api_key_requests_per_second': 30,
            'api_key_env': 'OPENALEX_API_KEY',
            'billing_activation': False,
            'paid_endpoints': False,
        },
        'licensing': {
            'data_license': 'CC0 per https://help.openalex.org/access/pricing/',
            'abstract_rights': (
                'OpenAlex data is stated as CC0, but the provenance and '
                'redistribution rights of abstract text are not independently '
                'verified here; this pipeline does not claim all provider text '
                'is CC0.'),
        },
    },
}

PRIOR_STATE_RANK = {
    'unqueried': 0,
    'source_unknown': 1,
    'source_rejected_text': 1,
    'source_too_short': 1,
    'source_invalid_abstract': 1,
    'source_placeholder': 1,
    'source_title_copy': 1,
    'source_quarantined': 1,
    'source_has_no_abstract': 2,
}
UNQUERIED_STATES = frozenset({'unqueried'})
EXHAUSTED_STATES = frozenset({'source_has_no_abstract'})
REJECTED_TEXT_STATES = frozenset({
    'source_rejected_text', 'source_too_short', 'source_invalid_abstract',
    'source_placeholder', 'source_title_copy', 'source_quarantined',
    'source_unknown',
})

S2_HASH = re.compile(
    r'^(?:https?://(?:www\.)?semanticscholar\.org/paper/)?([0-9a-fA-F]{40})'
    r'(?:[/?#].*)?$')
PROCEEDINGS_PREFIXES = (
    'proceedings', 'front matter', 'table of contents', 'preface',
    'editorial', 'book of abstracts', 'abstracts of', 'author index',
    'subject index', 'volume ', 'vol. ', 'special issue', 'index of',
    'foreword', 'masthead', 'in memoriam',
)
PROCEEDINGS_PATTERNS = (
    re.compile(r'\bproceedings\b', re.IGNORECASE),
    re.compile(r'\bvolume\s+\d+\b', re.IGNORECASE),
    re.compile(r'\bvol\.?\s+\d+\b', re.IGNORECASE),
    re.compile(r'\bworkshop proceedings\b', re.IGNORECASE),
    re.compile(r'\bconference proceedings\b', re.IGNORECASE),
    re.compile(r'\bpart\s+\d+\b', re.IGNORECASE),
)
FORBIDDEN_LABEL_KEYS = frozenset({
    'label', 'labels', 'label_value', 'priority_label', 'rating', 'ratings',
    'relevance', 'relevance_label',
})


class AcquisitionError(RuntimeError):
    """Invalid audit, immutable output conflict or impossible request plan."""


class TransportError(RuntimeError):
    """A bounded HTTP transport failure with a credential-free message."""


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: dict
    body: bytes
    elapsed_seconds: float


@dataclass(frozen=True)
class RequestSpec:
    source: str
    kind: str
    method: str
    url: str
    body: dict | None
    fields: tuple
    lookups: tuple
    query_meta: dict


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True,
                      separators=(',', ':'), allow_nan=False)


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def now_utc():
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def _id_key(value):
    if isinstance(value, str) and value.isdigit():
        return (0, int(value), value)
    return (1, 0, str(value))


def _sanitize(text, secret):
    if secret and isinstance(text, str):
        return text.replace(secret, '[REDACTED]')
    return text


def _assert_no_label_fields(value, location='document'):
    if isinstance(value, dict):
        for key, child in value.items():
            lowered = str(key).lower()
            if lowered in FORBIDDEN_LABEL_KEYS:
                raise AcquisitionError(
                    f'{location}.{key}: label fields are prohibited')
            if lowered in {'labels_included', 'label_free'}:
                if child not in (False, True):
                    raise AcquisitionError(
                        f'{location}.{key}: expected a boolean guard')
                if lowered == 'labels_included' and child is True:
                    raise AcquisitionError(
                        f'{location}.{key}: audit must be label-free')
                continue
            _assert_no_label_fields(child, f'{location}.{key}')
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_no_label_fields(child, f'{location}[{index}]')


def _text_field(value, name):
    if value is None:
        return ''
    if not isinstance(value, str):
        raise AcquisitionError(f'{name} must be a string, got {type(value).__name__}')
    return value


def normalize_pending_row(row, index):
    if not isinstance(row, dict):
        raise AcquisitionError(f'pending[{index}] must be an object')
    for key in ('id', 'title', 'venue', 'year', 'authors', 'doi'):
        if key not in row:
            raise AcquisitionError(f'pending[{index}] is missing {key!r}')
    paper_id = row['id']
    if not isinstance(paper_id, str) or not paper_id.strip():
        raise AcquisitionError(f'pending[{index}].id must be a nonempty string')
    year = row['year']
    if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
        raise AcquisitionError(f'pending[{index}].year must be an integer or null')
    record = {
        'id': paper_id,
        'title': _text_field(row['title'], f'pending[{index}].title'),
        'venue': _text_field(row['venue'], f'pending[{index}].venue'),
        'year': year,
        'authors': _text_field(row['authors'], f'pending[{index}].authors'),
        'doi': _text_field(row['doi'], f'pending[{index}].doi'),
    }
    # Label-blind audit extras are preserved read-only; they never enter the
    # six-field identity record or an accepted recovery record.
    for key in ('dataset', 'match_status', 'content_status',
                'raw_content_status', 'match_failure_reason',
                'content_failure_reason', 'accepted_work_id',
                'confidence_class', 'competing_work_ids', 'quarantine',
                'prior_state'):
        if key in row:
            record[key] = row[key]
    prior = record.get('prior_state')
    if prior is not None and prior not in PRIOR_STATE_RANK:
        raise AcquisitionError(
            f'pending[{index}].prior_state is not a documented label-blind state: '
            f'{prior!r}')
    return record


def six_fields(paper):
    return {key: paper[key] for key in
            ('id', 'title', 'venue', 'year', 'authors', 'doi')}


def _accepted_metadata_matches(record, paper):
    stored = record.get('paper') or {}
    return all(stored.get(key) == paper.get(key)
               for key in ('id', 'title', 'venue', 'year', 'authors', 'doi'))


def load_audit(path):
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise AcquisitionError(f'cannot read metadata audit {path}: {exc}') from exc
    try:
        document = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AcquisitionError(f'invalid metadata audit JSON {path}: {exc}') from exc
    _assert_no_label_fields(document, 'audit')
    if not isinstance(document, dict):
        raise AcquisitionError('metadata audit must be a JSON object')
    pending = document.get('pending')
    if not isinstance(pending, list):
        raise AcquisitionError('metadata audit must contain a pending list')
    records = [normalize_pending_row(row, index)
               for index, row in enumerate(pending)]
    if len({record['id'] for record in records}) != len(records):
        raise AcquisitionError('metadata audit pending contains duplicate IDs')
    recovery = document.get('recovery')
    if recovery is None:
        recovery = {}
    if not isinstance(recovery, dict):
        raise AcquisitionError('metadata audit recovery must be an object')
    recovered_ids = recovery.get('recovered_ids') or []
    if not isinstance(recovered_ids, list) or not all(
            isinstance(value, str) and value for value in recovered_ids):
        raise AcquisitionError('metadata audit recovery.recovered_ids must be '
                               'a list of nonempty strings')
    return {
        'path': str(path),
        'sha256': sha256_bytes(raw),
        'size_bytes': len(raw),
        'document': document,
        'pending': records,
        'recovery': recovery,
        'recovered_ids': recovered_ids,
    }


def _s2_hash(value):
    if not isinstance(value, str):
        return None
    match = S2_HASH.match(value.strip())
    return match.group(1).casefold() if match else None


def _title_sha256(value):
    if not isinstance(value, str):
        return None
    text = ' '.join(value.split())
    return sha256_text(text) if text else None


def load_references_cache(path):
    """Load an immutable, label-free OpenAlex work-id hint cache.

    ``identities`` maps an audit paper id to a published OpenAlex work id and
    ``queries`` records the title that id was selected for.  The file checksum
    is recorded as provenance for the hint; it is never accepted as identity
    evidence.  Every identity is validated against the current audit title
    before it may become a request lookup.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise AcquisitionError(
            f'cannot read OpenAlex references cache {path}: {exc}') from exc
    try:
        document = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AcquisitionError(
            f'invalid OpenAlex references cache JSON {path}: {exc}') from exc
    _assert_no_label_fields(document, 'references')
    if not isinstance(document, dict):
        raise AcquisitionError('OpenAlex references cache must be an object')
    identities = document.get('identities')
    if not isinstance(identities, dict):
        raise AcquisitionError(
            'OpenAlex references cache must contain an identities object')
    normalized = {}
    for paper_id, value in identities.items():
        if not isinstance(paper_id, str) or not paper_id:
            raise AcquisitionError(
                'OpenAlex references identities keys must be nonempty strings')
        if value in (None, ''):
            continue
        work_id = normalize_openalex_work_id(value)
        if work_id is None:
            raise AcquisitionError(
                f'OpenAlex references identity for {paper_id} is not a valid '
                f'work id: {value!r}')
        normalized[paper_id] = work_id
    queries = document.get('queries')
    if queries is None:
        queries = []
    if not isinstance(queries, list):
        raise AcquisitionError(
            'OpenAlex references cache queries must be a list')
    titles = {}
    for index, row in enumerate(queries):
        if not isinstance(row, dict):
            raise AcquisitionError(f'references.queries[{index}] must be an object')
        paper_id = row.get('id')
        title = row.get('title')
        if not isinstance(paper_id, str) or not paper_id:
            raise AcquisitionError(
                f'references.queries[{index}].id must be a nonempty string')
        if not isinstance(title, str):
            raise AcquisitionError(
                f'references.queries[{index}].title must be a string')
        if paper_id in titles:
            raise AcquisitionError(
                f'references.queries contains duplicate id {paper_id!r}')
        titles[paper_id] = title
    return {
        'path': str(path),
        'sha256': sha256_bytes(raw),
        'size_bytes': len(raw),
        'identities': normalized,
        'queries': titles,
        'source': document.get('source'),
        'license': document.get('license'),
    }


def build_openalex_work_id_hints(papers, references):
    """Validate cached work ids/titles against the current audit records.

    A hint is valid only when the cache has an identity and a query title for
    the same audit id and the normalized titles agree.  The returned status is
    consumer-visible evidence; an invalid hint is never queried.
    """
    hints = {}
    for paper in papers:
        paper_id = paper['id']
        work_id = references['identities'].get(paper_id)
        cached_title = references['queries'].get(paper_id)
        current_title = ' '.join((paper.get('title') or '').split())
        common = {
            'references_sha256': references['sha256'],
            'query_title_sha256': _title_sha256(paper.get('title')),
            'cached_query_title_sha256': _title_sha256(cached_title),
        }
        if work_id is None:
            hints[paper_id] = {'status': 'missing-identity', 'work_id': None,
                               **common}
            continue
        if cached_title is None:
            hints[paper_id] = {'status': 'missing-query', 'work_id': work_id,
                               **common}
            continue
        if not current_title:
            hints[paper_id] = {'status': 'empty-title', 'work_id': work_id,
                               **common}
            continue
        try:
            same_title = (normalize_title(cached_title)
                          == normalize_title(current_title))
        except Exception:
            same_title = False
        if not same_title:
            hints[paper_id] = {'status': 'stale-query-title',
                               'work_id': work_id, **common}
            continue
        hints[paper_id] = {'status': 'valid', 'work_id': work_id, **common}
    return hints


def normalize_openalex_work_id(value):
    """Canonical ``W`` token for an OpenAlex work id or provider URL.

    Only the documented entity URL or a bare W-id is accepted.  The caller
    treats this as a lookup hint: identity still comes from the returned work
    content, never from the requested id itself.
    """
    if not isinstance(value, str):
        return None
    token = value.strip()
    if not token:
        return None
    lowered = token.casefold()
    for prefix in ('https://openalex.org/', 'http://openalex.org/'):
        if lowered.startswith(prefix):
            token = token[len(prefix):]
            break
    token = token.strip().strip('/')
    if '/' in token or not WORK_ID_RE.fullmatch(token):
        return None
    return token.upper()


def title_class(title):
    if not isinstance(title, str) or not title.strip():
        return 'missing', ['no-title']
    normalized = ' '.join(title.split())
    lowered = normalized.casefold()
    reasons = []
    if any(lowered.startswith(prefix) for prefix in PROCEEDINGS_PREFIXES):
        reasons.append('proceedings-or-frontmatter-prefix')
    if any(pattern.search(normalized) for pattern in PROCEEDINGS_PATTERNS):
        reasons.append('proceedings-or-volume-pattern')
    tokens = len(normalized.split())
    if reasons:
        return 'proceedings', reasons + [f'{tokens}-title-tokens']
    if tokens < 4:
        return 'short', ['fewer-than-4-title-tokens', f'{tokens}-title-tokens']
    return 'research', [f'{tokens}-title-tokens']


def _prior_state_for(paper, pending_priority):
    explicit = paper.get('prior_state')
    if explicit:
        return explicit, 'audit.prior_state'
    paper_id = paper['id']
    if isinstance(pending_priority, dict):
        for state, key in (
                ('unqueried', 'unqueried'),
                ('source_has_no_abstract', 'source_exhausted'),
                ('source_rejected_text', 'source_rejected_text')):
            values = pending_priority.get(key)
            if isinstance(values, list) and paper_id in values:
                return state, f'audit.pending_priority.{key}'
    status = paper.get('content_status')
    if status == 'not_attempted':
        return 'unqueried', 'pending.content_status'
    if status == 'no_abstract':
        return 'source_has_no_abstract', 'pending.content_status'
    if status == 'too_short':
        return 'source_too_short', 'pending.content_status'
    if status == 'invalid_abstract':
        return 'source_invalid_abstract', 'pending.content_status'
    if status == 'placeholder':
        return 'source_placeholder', 'pending.content_status'
    if status == 'title_copy':
        return 'source_title_copy', 'pending.content_status'
    if status == 'quarantined':
        return 'source_quarantined', 'pending.content_status'
    if status == 'usable':
        return 'unqueried', 'pending.content_status-usable-mismatch'
    return 'source_unknown', 'no-prior-state'


def order_pending(pending, pending_priority):
    ordered = []
    for paper in pending:
        prior, prior_source = _prior_state_for(paper, pending_priority)
        prior_rank = PRIOR_STATE_RANK.get(prior, PRIOR_STATE_RANK['source_unknown'])
        s2hash = _s2_hash(paper['doi'])
        doi = normalize_doi(paper['doi'])
        title_kind, title_reasons = title_class(paper['title'])
        if s2hash:
            identifier_class, identifier_rank = 's2-paperhash', 0
        elif doi['valid']:
            identifier_class, identifier_rank = 'doi', 0
        elif title_kind == 'research':
            identifier_class, identifier_rank = 'research-title', 1
        elif title_kind == 'proceedings':
            identifier_class, identifier_rank = 'proceedings-title', 2
        else:
            identifier_class, identifier_rank = 'title-only', 2
        proceedings_rank = {'research': 0, 'short': 1,
                            'proceedings': 2, 'missing': 2}[title_kind]
        reasons = [
            f'prior_state:{prior}',
            f'prior_rank:{prior_rank}',
            f'identifier:{identifier_class}',
            f'title_class:{title_kind}',
            prior_source,
        ] + title_reasons
        if doi['reason']:
            reasons.append(f'doi:{doi["reason"]}')
        ordered.append({
            'paper': paper,
            'prior_state': prior,
            'prior_rank': prior_rank,
            'identifier_class': identifier_class,
            'identifier_rank': identifier_rank,
            'proceedings_rank': proceedings_rank,
            'title_class': title_kind,
            's2_paperhash': s2hash,
            'doi_valid': doi['valid'],
            'doi_normalized': doi['normalized'],
            'reasons': reasons,
            'title_tokens': len(' '.join(paper['title'].split()).split()),
            'sort_key': (prior_rank, proceedings_rank, identifier_rank,
                         len(' '.join(paper['title'].split()).split()),
                         _id_key(paper['id'])),
        })
    ordered.sort(key=lambda item: item['sort_key'])
    for rank, item in enumerate(ordered, start=1):
        item['queue_rank'] = rank
    return ordered


class Budget:
    """Finite request and wall-clock budget with <=1 request/second spacing."""

    def __init__(self, limit, max_seconds, rate, clock=time.monotonic,
                 sleeper=time.sleep):
        if limit < 0:
            raise AcquisitionError('limit must be nonnegative')
        if not math.isfinite(max_seconds) or max_seconds <= 0:
            raise AcquisitionError('max_seconds must be finite and positive')
        if not (0 < rate <= 1.0):
            raise AcquisitionError('rate must be in (0, 1] requests/second')
        self.limit = limit
        self.max_seconds = max_seconds
        self.rate = rate
        self.clock = clock
        self.sleeper = sleeper
        self.started = clock()
        self.last = None
        self.used = 0

    @property
    def remaining(self):
        return max(0, self.limit - self.used)

    def deadline_reached(self):
        return self.clock() - self.started >= self.max_seconds

    def can_start(self):
        return self.remaining > 0 and not self.deadline_reached()

    def wait(self):
        if self.deadline_reached():
            raise AcquisitionError('overall budget expired before request')
        now = self.clock()
        if self.last is not None:
            delay = (1.0 / self.rate) - (now - self.last)
            if delay > 0:
                self.sleeper(delay)
        self.last = self.clock()
        if self.deadline_reached():
            raise AcquisitionError('overall budget expired before request')

    def consume(self):
        self.used += 1


class HTTPTransport:
    """No redirects, fixed host allowlist, bounded body, explicit timeout."""

    def __init__(self, allowed_hosts=(S2_HOST, OPENALEX_HOST),
                 max_bytes=10_000_000, context=None):
        self.allowed_hosts = frozenset(allowed_hosts)
        self.max_bytes = max_bytes
        self.context = context or ssl.create_default_context()

    def request(self, method, url, body, headers, timeout):
        parts = urlsplit(url)
        if parts.scheme != 'https' or parts.hostname not in self.allowed_hosts:
            raise TransportError(
                f'refusing non-allowlisted URL host: {parts.hostname!r}')
        path = parts.path or '/'
        if parts.query:
            path += '?' + parts.query
        connection = http.client.HTTPSConnection(
            parts.hostname, parts.port or 443, timeout=timeout,
            context=self.context)
        started = time.monotonic()
        try:
            connection.request(method, path, body=body, headers=dict(headers))
            response = connection.getresponse()
            data = response.read(self.max_bytes + 1)
            if len(data) > self.max_bytes:
                raise TransportError('response exceeds the configured byte bound')
            received = {key.lower(): value for key, value in response.getheaders()}
            return HttpResponse(response.status, received, data,
                                time.monotonic() - started)
        except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
            raise TransportError(
                f'transport failure: {type(exc).__name__}: {exc}') from exc
        finally:
            connection.close()


def _url_allowed(url, source):
    parts = urlsplit(url)
    if parts.scheme != 'https':
        return False
    if source == 'semantic-scholar':
        return (parts.hostname == S2_HOST
                and parts.path.startswith('/graph/v1/paper/')
                and '/text' not in parts.path
                and '/snippet' not in parts.path)
    return (parts.hostname == OPENALEX_HOST
            and parts.path.startswith('/works')
            and 'search=' not in (parts.query or '')
            and '/text' not in parts.path)


def _headers_for(source, use_env_keys, environ):
    headers = {
        'Accept': 'application/json',
        'User-Agent': 'reading-priority-metadata-recovery/1 (label-free)',
    }
    secret = ''
    access_mode = 'anonymous'
    if use_env_keys:
        env_name = SOURCE_DOCUMENTATION[source]['access']['api_key_env']
        value = environ.get(env_name, '')
        if isinstance(value, str) and value.strip():
            secret = value.strip()
            access_mode = 'api-key'
            if source == 'semantic-scholar':
                headers['x-api-key'] = secret
            else:
                headers['Authorization'] = f'Bearer {secret}'
    return headers, access_mode, secret


def _request_id(spec):
    payload = {
        'version': ACQUISITION_VERSION,
        'source': spec.source,
        'kind': spec.kind,
        'method': spec.method,
        'url': spec.url,
        'body': spec.body,
        'fields': list(spec.fields),
    }
    if spec.kind == 'openalex-work-id':
        # The URL only encodes the requested id set, so a unit produced for a
        # different paper->id binding must never be reused for another paper.
        payload['lookups'] = list(spec.lookups)
    return fingerprint(payload)


def build_s2_batch_spec(papers):
    if not papers:
        raise AcquisitionError('empty Semantic Scholar batch')
    if len(papers) > S2_BATCH_LIMIT:
        raise AcquisitionError(
            f'Semantic Scholar batch limit is {S2_BATCH_LIMIT}, got {len(papers)}')
    ids = []
    lookups = []
    kinds = Counter()
    for paper in papers:
        kind = paper.get('_batch_kind')
        if kind == 's2-paperhash':
            value = paper['_s2_paperhash']
            identifier = value
        elif kind == 's2-doi':
            value = paper['_doi_normalized']
            identifier = f'DOI:{value}'
        else:
            raise AcquisitionError(
                f'unknown Semantic Scholar batch kind {kind!r}')
        kinds[kind] += 1
        ids.append(identifier)
        lookups.append({'paper_id': paper['id'], 'kind': kind, 'lookup': value})
    url = (f'{S2_BASE}/paper/batch?fields='
           + quote(','.join(S2_FIELDS), safe=','))
    spec = RequestSpec(
        source='semantic-scholar',
        kind='s2-batch',
        method='POST',
        url=url,
        body={'ids': ids},
        fields=S2_FIELDS,
        lookups=tuple(lookups),
        query_meta={'batch_kinds': dict(sorted(kinds.items())),
                    'ids': ids},
    )
    if 'abstract' not in spec.fields:
        raise AcquisitionError('Semantic Scholar request must ask for abstract')
    if not _url_allowed(spec.url, spec.source):
        raise AcquisitionError(f'disallowed Semantic Scholar URL {spec.url}')
    return spec


def _s2_search_query(title):
    # The documented search contract says hyphenated terms yield no matches;
    # replace hyphens with spaces without changing the identity comparison.
    return ' '.join(title.replace('-', ' ').split())


def build_s2_search_spec(paper):
    query = _s2_search_query(paper['title'])
    if not query:
        raise AcquisitionError(f'paper {paper["id"]} has no searchable title')
    params = {
        'query': query,
        'limit': S2_SEARCH_LIMIT,
        'fields': ','.join(S2_SEARCH_FIELDS),
    }
    if isinstance(paper['year'], int):
        params['year'] = str(paper['year'])
    url = f'{S2_BASE}/paper/search?' + urlencode(params, safe=',')
    spec = RequestSpec(
        source='semantic-scholar',
        kind='s2-title-year',
        method='GET',
        url=url,
        body=None,
        fields=S2_SEARCH_FIELDS,
        lookups=({'paper_id': paper['id'], 'kind': 's2-title-year',
                  'lookup': sha256_text(query)},),
        query_meta={'query': query, 'year': paper['year']},
    )
    if 'abstract' not in spec.fields:
        raise AcquisitionError('Semantic Scholar search must ask for abstract')
    if not _url_allowed(spec.url, spec.source):
        raise AcquisitionError(f'disallowed Semantic Scholar URL {spec.url}')
    return spec


def build_openalex_doi_spec(paper, config, bridge=None):
    doi = normalize_doi(bridge['doi'] if bridge else paper['doi'])
    if not doi['valid']:
        raise AcquisitionError(f'paper {paper["id"]} has no valid DOI')
    select = ','.join(config['source']['select_fields'])
    url = (f'{OPENALEX_BASE}/works/doi:{quote(doi["normalized"], safe="/")}'
           f'?select={select}')
    spec = RequestSpec(
        source='openalex',
        kind='openalex-doi',
        method='GET',
        url=url,
        body=None,
        fields=tuple(config['source']['select_fields']),
        lookups=({'paper_id': paper['id'], 'kind': 'openalex-doi',
                  'lookup': doi['normalized']},),
        query_meta={'doi': doi['normalized'],
                    **({'identifier_bridge': bridge} if bridge else {})},
    )
    if 'abstract_inverted_index' not in spec.fields:
        raise AcquisitionError('OpenAlex request must ask for abstract index')
    if not _url_allowed(spec.url, spec.source):
        raise AcquisitionError(f'disallowed OpenAlex URL {spec.url}')
    return spec


def build_openalex_title_spec(paper, config):
    six = six_fields(paper)
    routes = plan_routes(six, config)
    use_year = isinstance(paper['year'], int)
    route = routes[1] if use_year else routes[2]
    query = build_query(route, config)
    if query is None:
        raise AcquisitionError(f'paper {paper["id"]} has no title query')
    kind = 'openalex-title-year' if use_year else 'openalex-title'
    spec = RequestSpec(
        source='openalex',
        kind=kind,
        method='GET',
        url=query['url'],
        body=None,
        fields=tuple(query['semantic'].get('select', config['source']['select_fields'])),
        lookups=({'paper_id': paper['id'], 'kind': kind,
                  'lookup': query['query_key']},),
        query_meta={'route': route['route'], 'year': paper['year'],
                    'title_sha256': sha256_text(' '.join(paper['title'].split()))},
    )
    if 'abstract_inverted_index' not in spec.fields:
        raise AcquisitionError('OpenAlex title query must ask for abstract index')
    if not _url_allowed(spec.url, spec.source):
        raise AcquisitionError(f'disallowed OpenAlex URL {spec.url}')
    return spec


def build_openalex_work_id_spec(papers, config, references=None):
    """Build one documented OR-filter request for up to 100 work ids.

    The request asks for the established identity fields plus the abstract
    index.  Published ``topics``/``keywords``/``referenced_works`` are included
    for new raw responses only; they are preserved in the unit body and never
    enter matching, acceptance or any label.
    """
    if not papers:
        raise AcquisitionError('empty OpenAlex work-id batch')
    if len(papers) > OPENALEX_WORK_ID_LIMIT:
        raise AcquisitionError(
            f'OpenAlex work-id batch limit is {OPENALEX_WORK_ID_LIMIT}, '
            f'got {len(papers)}')
    select = list(config['source']['select_fields'])
    for field in OPENALEX_WORK_ID_EXTRA_FIELDS:
        if field not in select:
            select.append(field)
    lookups = []
    requested = []
    seen = set()
    for paper in papers:
        work_id = normalize_openalex_work_id(paper.get('_openalex_work_id'))
        if work_id is None:
            raise AcquisitionError(
                f'paper {paper.get("id")!r} has no validated OpenAlex '
                'work-id hint')
        if work_id not in seen:
            seen.add(work_id)
            requested.append(work_id)
        hint = {
            'work_id': work_id,
            'query_title_sha256': _title_sha256(paper.get('title')),
        }
        if references is not None:
            hint['references_sha256'] = references['sha256']
            hint['references_path'] = references['path']
        lookups.append({'paper_id': paper['id'], 'kind': 'openalex-work-id',
                        'lookup': work_id, 'hint': hint})
    filter_value = '|'.join(sorted(requested))
    select_value = ','.join(select)
    url = (f'{OPENALEX_BASE}/works?filter=ids.openalex:'
           f'{quote(filter_value, safe="|")}'
           f'&per-page={len(requested)}'
           f'&select={quote(select_value, safe=",")}')
    spec = RequestSpec(
        source='openalex',
        kind='openalex-work-id',
        method='GET',
        url=url,
        body=None,
        fields=tuple(select),
        lookups=tuple(lookups),
        query_meta={
            'work_ids': sorted(requested),
            'per_page': len(requested),
            'references': ({'source': 'references-cache',
                            'path': references['path'],
                            'sha256': references['sha256']}
                           if references is not None else None),
        },
    )
    if 'abstract_inverted_index' not in spec.fields:
        raise AcquisitionError(
            'OpenAlex work-id query must ask for abstract index')
    if not _url_allowed(spec.url, spec.source):
        raise AcquisitionError(f'disallowed OpenAlex URL {spec.url}')
    return spec


def unit_checksum(unit):
    payload = {key: value for key, value in unit.items() if key != 'checksum'}
    return fingerprint(payload)


def _unit_path(out_dir, request_id):
    return Path(out_dir) / 'responses' / f'{request_id}.json'


def _response_file(out_dir, request_id):
    return f'responses/{request_id}.json'


def _write_exclusive_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + '\n'
    fd, temporary = tempfile.mkstemp(prefix='.tmp-', suffix='.json',
                                     dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise AcquisitionError(
                f'refusing to overwrite immutable file {path}') from exc
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _replace_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + '\n'
    fd, temporary = tempfile.mkstemp(prefix='.tmp-', suffix='.json',
                                     dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def load_response_units(out_dir):
    directory = Path(out_dir) / 'responses'
    units = []
    if not directory.exists():
        return units
    for path in sorted(directory.glob('*.json')):
        try:
            unit = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise AcquisitionError(f'cannot read response unit {path}: {exc}') from exc
        if not isinstance(unit, dict):
            raise AcquisitionError(f'response unit {path} is not an object')
        request_id = unit.get('request_id')
        if request_id != path.stem:
            raise AcquisitionError(
                f'response unit {path} has request_id {request_id!r}')
        checksum = unit.get('checksum')
        if checksum != unit_checksum(unit):
            raise AcquisitionError(f'response unit checksum mismatch: {path}')
        units.append((path, unit))
    return units


def _unit_body(unit):
    body = unit.get('body')
    if body is not None:
        return body
    text = unit.get('body_text')
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _parse_s2_batch(unit):
    if unit.get('status') != 200:
        return None, f'http-{unit.get("status")}'
    if unit.get('transport_error'):
        return None, 'transport-failure'
    body = _unit_body(unit)
    ids = (unit.get('request_body') or {}).get('ids')
    if not isinstance(body, list) or not isinstance(ids, list):
        return None, 'malformed-batch-response'
    if len(body) != len(ids):
        return None, 'batch-length-mismatch'
    return body, None


def _parse_s2_search(unit):
    if unit.get('status') != 200:
        return None, False, f'http-{unit.get("status")}'
    if unit.get('transport_error'):
        return None, False, 'transport-failure'
    body = _unit_body(unit)
    if not isinstance(body, dict) or not isinstance(body.get('data'), list):
        return None, False, 'malformed-search-response'
    data = body['data']
    total = body.get('total')
    truncated = isinstance(total, int) and total > len(data)
    return data, truncated, None


def _parse_openalex_single(unit):
    if unit.get('status') == 404:
        return None, 'not-found'
    if unit.get('status') != 200:
        return None, f'http-{unit.get("status")}'
    if unit.get('transport_error'):
        return None, 'transport-failure'
    body = _unit_body(unit)
    if not isinstance(body, dict):
        return None, 'malformed-single-response'
    return body, None


def _parse_openalex_search(unit):
    if unit.get('status') == 404:
        return None, False, 'not-found'
    if unit.get('status') != 200:
        return None, False, f'http-{unit.get("status")}'
    if unit.get('transport_error'):
        return None, False, 'transport-failure'
    body = _unit_body(unit)
    if not isinstance(body, dict) or not isinstance(body.get('results'), list):
        return None, False, 'malformed-search-response'
    results = body['results']
    meta = body.get('meta') if isinstance(body.get('meta'), dict) else {}
    count = meta.get('count')
    per_page = meta.get('per_page')
    truncated = (isinstance(count, int) and isinstance(per_page, int)
                 and count > per_page)
    return results, truncated, None


def bind_openalex_work_results(unit):
    """Bind each returned work to a *requested* exact work id.

    Provider result order is never evidence: a work attaches only when its
    returned ``id`` casefolds to one of the ids this unit requested.  Duplicate
    identical entries collapse; conflicting duplicates, absent requested ids,
    non-object entries and returned ids outside the requested set are reported
    and never bound to another paper.
    """
    requested = []
    for lookup in unit.get('lookups', ()):
        work_id = normalize_openalex_work_id(lookup.get('lookup'))
        if work_id is not None:
            requested.append(work_id)
    requested_set = set(requested)
    report = {
        'requested_ids': sorted(requested_set),
        'works_by_id': {},
        'unbound': [],
        'conflicting_duplicate_ids': [],
        'missing_ids': [],
        'truncated': False,
        'error': None,
    }
    results, truncated, error = _parse_openalex_search(unit)
    report['truncated'] = bool(truncated)
    if error is not None or results is None:
        report['error'] = error
        return report
    grouped = defaultdict(list)
    for work in results:
        if not isinstance(work, dict):
            report['unbound'].append({'returned_id': None,
                                      'reason': 'non-object-result'})
            continue
        returned = normalize_openalex_work_id(work.get('id'))
        if returned is None or returned not in requested_set:
            report['unbound'].append({
                'returned_id': (returned if returned is not None
                                else work.get('id')),
                'reason': 'returned-id-not-requested'})
            continue
        grouped[returned].append(work)
    for work_id in sorted(grouped):
        works = grouped[work_id]
        signatures = set()
        unique = []
        for work in works:
            try:
                signature = sha256_text(canonical(work))
            except (TypeError, ValueError):
                signature = sha256_text(json.dumps(
                    work, sort_keys=True, ensure_ascii=True,
                    separators=(',', ':'), default=str))
            if signature in signatures:
                continue
            signatures.add(signature)
            unique.append(work)
        if len(unique) > 1:
            report['conflicting_duplicate_ids'].append(work_id)
            continue
        report['works_by_id'][work_id] = unique[0]
    bound = set(report['works_by_id']) | set(report['conflicting_duplicate_ids'])
    report['missing_ids'] = sorted(requested_set - bound)
    return report


def binding_summary(unit):
    """Compact, serialisable evidence for one work-id batch unit."""
    report = bind_openalex_work_results(unit)
    return {
        'request_id': unit['request_id'],
        'requested_ids': report['requested_ids'],
        'returned_ids': sorted(report['works_by_id']),
        'conflicting_duplicate_ids': report['conflicting_duplicate_ids'],
        'missing_ids': report['missing_ids'],
        'unbound_returned_ids': [entry.get('returned_id')
                                 for entry in report['unbound']],
        'truncated': report['truncated'],
        'error': report['error'],
    }


def _work_id_results(unit):
    report = bind_openalex_work_results(unit)
    for lookup in unit.get('lookups', ()):
        work_id = normalize_openalex_work_id(lookup.get('lookup'))
        if report['error'] is not None:
            yield lookup, None, report['error'], report['truncated']
        elif work_id is None:
            yield lookup, None, 'invalid-requested-work-id', False
        elif work_id in report['conflicting_duplicate_ids']:
            yield lookup, None, 'duplicate-work-id-conflict', False
        elif work_id in report['works_by_id']:
            yield (lookup, report['works_by_id'][work_id], None,
                   report['truncated'])
        else:
            yield lookup, None, 'requested-work-id-not-returned', False


def _candidate_from_s2(work):
    if not isinstance(work, dict):
        return None
    paper_id = work.get('paperId')
    if not isinstance(paper_id, str) or not paper_id.strip():
        return None
    title = work.get('title')
    title = title if isinstance(title, str) and title.strip() else None
    normalized = None
    if title is not None:
        try:
            normalized = normalize_title(title)
        except Exception:
            normalized = None
    external = work.get('externalIds')
    external = external if isinstance(external, dict) else {}
    doi_input = None
    for key, value in external.items():
        if isinstance(key, str) and key.casefold() == 'doi':
            doi_input = value
            break
    doi = normalize_doi(doi_input or '')
    authors = []
    for author in work.get('authors') or ():
        if isinstance(author, dict) and isinstance(author.get('name'), str):
            authors.append(author['name'])
    source_names = []
    if isinstance(work.get('venue'), str) and work['venue'].strip():
        source_names.append(work['venue'].strip())
    publication_venue = work.get('publicationVenue')
    if isinstance(publication_venue, dict):
        if isinstance(publication_venue.get('name'), str):
            source_names.append(publication_venue['name'])
        alternate_names = publication_venue.get('alternate_names')
        if isinstance(alternate_names, (list, tuple)):
            for name in alternate_names:
                if isinstance(name, str):
                    source_names.append(name)
    journal = work.get('journal')
    if isinstance(journal, dict) and isinstance(journal.get('name'), str):
        source_names.append(journal['name'])
    publication_types = work.get('publicationTypes')
    work_type = (publication_types[0] if isinstance(publication_types, list)
                 and publication_types else None)
    return {
        'work_id': paper_id,
        'doi': doi['normalized'],
        'doi_input': doi_input,
        'title': title,
        'normalized_title': normalized,
        'year': (work.get('year')
                 if isinstance(work.get('year'), int)
                 and not isinstance(work.get('year'), bool) else None),
        'authors': authors,
        'source_names': source_names,
        'type': work_type,
        'record_dates': {'publicationDate': work.get('publicationDate')},
        'abstract_text': work.get('abstract'),
        'external_ids': external,
        'corpus_id': work.get('corpusId'),
        'url': work.get('url'),
    }


def _paper_s2_hash(paper):
    return _s2_hash(paper.get('doi'))


def _strict_identity_rejection(paper, candidate, acquisition):
    kind = acquisition['kind']
    lookup = acquisition['lookup']
    doi = normalize_doi(paper.get('doi', ''))
    candidate_doi = candidate.get('doi')
    if kind == 's2-doi':
        if not doi['valid'] or candidate_doi != doi['normalized']:
            return 'doi-lookup-conflict'
    if kind == 'openalex-doi':
        requested = normalize_doi(lookup)
        if not requested['valid'] or candidate_doi != requested['normalized']:
            return 'doi-lookup-conflict'
        if not doi['valid']:
            bridge = (acquisition.get('query_meta') or {}).get('identifier_bridge') or {}
            if (bridge.get('source') != 'semantic-scholar'
                    or bridge.get('work_id') != _paper_s2_hash(paper)
                    or not bridge.get('work_id')
                    or bridge.get('doi') != requested['normalized']
                    or not bridge.get('request_id')
                    or not bridge.get('response_checksum')):
                return 'unverified-doi-bridge'
    if doi['valid'] and candidate_doi is not None and candidate_doi != doi['normalized']:
        return 'doi-conflict'
    paper_hash = _paper_s2_hash(paper)
    if kind == 's2-paperhash':
        if str(candidate.get('work_id', '')).casefold() != str(lookup).casefold():
            return 'paperhash-conflict'
    if kind == 'openalex-work-id':
        requested = normalize_openalex_work_id(lookup)
        returned = normalize_openalex_work_id(candidate.get('work_id'))
        if requested is None or returned != requested:
            return 'work-id-lookup-conflict'
    if (paper_hash and candidate_doi is None
            and acquisition.get('source') == 'semantic-scholar'):
        # Same-namespace check only: an S2 paperId must match an S2 paper hash
        # recorded in the audit DOI field.  An OpenAlex W-id or publisher URL
        # is a different namespace and is not identity evidence either way.
        work_id = str(candidate.get('work_id', '')).casefold()
        if work_id != paper_hash:
            return 'paperhash-conflict'
    return None


def _abstract_for(paper, candidate, acquisition, config):
    if acquisition['source'] == 'semantic-scholar':
        text = candidate.get('abstract_text')
        if not isinstance(text, str):
            return None, 'source-abstract-null'
        if not text.strip():
            return None, 'source-abstract-empty'
        screen = screen_content(paper['title'], text, config)
        if screen['content_status'] != 'usable':
            return None, (f'abstract-screen:{screen["content_status"]}:'
                          f'{screen["reason"]}')
        return {
            'text': text,
            'sha256': exact_fingerprint(text),
            'whitespace_sha256': whitespace_fingerprint(text),
            'token_count': token_count(text),
            'content_status': 'usable',
            'quality_screens': screen,
            'reconstruction': {'reconstructor': 'provider-plain-text-v1',
                               'status': 'plain-text'},
        }, None
    reconstructed = reconstruct(candidate.get('abstract_inverted_index'), config)
    if reconstructed['status'] != 'reconstructed':
        return None, (f'source-abstract-missing:'
                      f'{reconstructed.get("reason")}')
    text = reconstructed['abstract_text']
    screen = screen_content(paper['title'], text, config)
    if screen['content_status'] != 'usable':
        return None, (f'abstract-screen:{screen["content_status"]}:'
                      f'{screen["reason"]}')
    return {
        'text': text,
        'sha256': exact_fingerprint(text),
        'whitespace_sha256': whitespace_fingerprint(text),
        'token_count': token_count(text),
        'content_status': 'usable',
        'quality_screens': screen,
        'reconstruction': {
            'reconstructor': CONTENT_VERSION,
            'status': reconstructed['status'],
            'token_count': reconstructed['token_count'],
        },
    }, None


def _candidate_key(candidate):
    if candidate.get('doi'):
        return ('doi', candidate['doi'])
    return ('work', str(candidate.get('work_id')))


def _evaluate_candidates_for_paper(paper, results, config):
    """Evaluate each source result independently, then merge exact identities.

    ``evaluate_candidates`` is reused for its established title/year/venue/
    author/DOI rules.  The wrapper avoids treating the same DOI returned by two
    providers as two competing works while retaining real ambiguity.
    """
    if not isinstance(paper.get('title'), str) or not paper['title'].strip():
        return {
            'status': 'identity-rejected',
            'chosen': None,
            'abstract': None,
            'abstract_reason': None,
            'failure_reason': 'missing-title',
            'evaluated': [],
        }
    evaluated = []
    for entry in results:
        work = entry.get('work')
        if not isinstance(work, dict):
            continue
        if entry['source'] == 'semantic-scholar':
            candidate = _candidate_from_s2(work)
        else:
            try:
                candidate = candidate_from_work(work)
            except Exception:
                candidate = None
        if not candidate or not candidate.get('work_id'):
            evaluated.append({'entry': entry, 'candidate': None,
                              'decision': None,
                              'failure': 'candidate-without-work-id'})
            continue
        candidate = dict(candidate)
        candidate['routes'] = [entry['kind']]
        candidate['_acquisition'] = {
            'source': entry['source'],
            'kind': entry['kind'],
            'lookup': entry['lookup'],
            'request_id': entry['request_id'],
            'response_file': entry['response_file'],
            'response_checksum': entry['response_checksum'],
            'response_body_sha256': entry.get('response_body_sha256'),
            'response_url': entry.get('response_url'),
            'response_status': entry.get('response_status'),
            'retrieved_at': entry.get('retrieved_at'),
            'access_mode': entry.get('access_mode'),
            'query_meta': entry.get('query_meta'),
        }
        decision = evaluate_candidates(
            paper, [candidate],
            [{'route': entry['kind'], 'truncated': entry.get('truncated', False)}],
            config)
        if decision['match_status'] != 'confirmed':
            failure = decision.get('failure_reason') or decision['match_status']
            candidate_decisions = decision.get('candidates') or []
            if candidate_decisions:
                specific = (candidate_decisions[0].get('evidence') or {}).get(
                    'reason')
                if specific:
                    failure = specific
            evaluated.append({
                'entry': entry,
                'candidate': candidate,
                'decision': decision,
                'failure': failure,
            })
            continue
        rejection = _strict_identity_rejection(paper, candidate,
                                               candidate['_acquisition'])
        if rejection is not None:
            decision = dict(decision)
            decision['match_status'] = 'candidate-only'
            decision['accepted_work_id'] = None
            decision['failure_reason'] = rejection
            decision['strict_rejection'] = rejection
            evaluated.append({'entry': entry, 'candidate': candidate,
                              'decision': decision, 'failure': rejection})
            continue
        evaluated.append({'entry': entry, 'candidate': candidate,
                          'decision': decision, 'failure': None})

    eligible = [item for item in evaluated if item['failure'] is None]
    groups = defaultdict(list)
    for item in eligible:
        groups[_candidate_key(item['candidate'])].append(item)
    if len(groups) == 1:
        group = next(iter(groups.values()))
        reasons = []
        for item in group:
            abstract, reason = _abstract_for(
                paper, item['candidate'], item['candidate']['_acquisition'],
                config)
            if abstract is not None:
                return {
                    'status': 'accepted-candidate',
                    'chosen': item,
                    'abstract': abstract,
                    'abstract_reason': None,
                    'group_size': len(group),
                    'alternatives': [
                        {'source': other['candidate']['_acquisition']['source'],
                         'work_id': other['candidate']['work_id']}
                        for other in group if other is not item],
                    'evaluated': evaluated,
                }
            reasons.append(reason)
        # All members matched identity but none produced usable text.
        return {
            'status': 'matched-no-usable-abstract',
            'chosen': group[0],
            'abstract': None,
            'abstract_reason': reasons[0] if reasons else 'source-abstract-missing',
            'group_size': len(group),
            'evaluated': evaluated,
        }
    if len(groups) > 1:
        competing = sorted({
            item['candidate']['work_id'] for group in groups.values()
            for item in group})
        return {
            'status': 'ambiguous-identity',
            'chosen': None,
            'abstract': None,
            'abstract_reason': None,
            'competing_work_ids': competing,
            'evaluated': evaluated,
        }
    # No candidate passed identity.  Report the most specific observed reason.
    failures = [item['failure'] for item in evaluated if item['failure']]
    if not failures:
        failure = 'no-candidate-returned'
    else:
        priority = ('doi-lookup-conflict', 'doi-conflict',
                    'work-id-lookup-conflict', 'paperhash-conflict',
                    'multiple-eligible-candidates')
        failure = next((value for value in priority if value in failures),
                       failures[0])
    return {
        'status': 'identity-rejected',
        'chosen': None,
        'abstract': None,
        'abstract_reason': None,
        'failure_reason': failure,
        'evaluated': evaluated,
    }


def _accepted_record(out_dir, paper, result, config):
    chosen = result['chosen']
    candidate = chosen['candidate']
    acquisition = candidate['_acquisition']
    abstract = result['abstract']
    unit_status = acquisition.get('response_status')
    record = {
        'schema_version': ACCEPTED_SCHEMA,
        'kind': 'label-free recovered abstract',
        'paper': six_fields(paper),
        'source': {
            'source_id': acquisition['source'],
            'provider': SOURCE_DOCUMENTATION[acquisition['source']]['provider'],
            'request_id': acquisition['request_id'],
            'response_file': acquisition['response_file'],
            'response_checksum': acquisition['response_checksum'],
            'response_body_sha256': acquisition['response_body_sha256'],
            'url': acquisition['response_url'],
            'http_status': unit_status,
            'retrieved_at': acquisition['retrieved_at'],
            'access_mode': acquisition['access_mode'],
            'lookup_kind': acquisition['kind'],
            'lookup_value': acquisition['lookup'],
            'query_meta': acquisition.get('query_meta'),
        },
        'identity': {
            'match_status': 'confirmed',
            'confidence_class': chosen['decision'].get('confidence_class'),
            'evidence': chosen['decision'].get('evidence'),
            'strict_rules': [
                'normalized-title-and-year-per-abstract-match-v1',
                'doi-or-venue-author-context',
                'doi-lookup-requires-returned-doi-equality',
                'paperhash-lookup-requires-returned-paper-id-equality',
                *(['work-id-lookup-requires-exact-returned-work-id']
                  if acquisition['kind'] == 'openalex-work-id' else []),
            ],
            'candidate': {
                'work_id': candidate.get('work_id'),
                'title': candidate.get('title'),
                'year': candidate.get('year'),
                'doi': candidate.get('doi'),
                'authors': candidate.get('authors'),
                'source_names': candidate.get('source_names'),
                'type': candidate.get('type'),
                'external_ids': candidate.get('external_ids'),
                'corpus_id': candidate.get('corpus_id'),
                'url': candidate.get('url'),
            },
            'deduplicated_sources': result.get('alternatives') or [],
        },
        'abstract': {
            **abstract,
            'source_field': ('abstract' if acquisition['source'] == 'semantic-scholar'
                             else 'abstract_inverted_index'),
        },
        'license': SOURCE_DOCUMENTATION[acquisition['source']]['licensing'],
        'recovered_utc': now_utc(),
    }
    if 'dataset' in paper:
        record['paper']['dataset'] = paper['dataset']
    _assert_no_label_fields(record, 'accepted-record')
    return record


def _accepted_path(out_dir, paper_id):
    if not re.fullmatch(r'[A-Za-z0-9._-]+', str(paper_id)):
        raise AcquisitionError(
            f'paper id {paper_id!r} is unsafe for an accepted filename')
    return Path(out_dir) / 'accepted' / f'{paper_id}.json'


def load_accepted_records(out_dir):
    directory = Path(out_dir) / 'accepted'
    records = {}
    if not directory.exists():
        return records
    for path in sorted(directory.glob('*.json')):
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise AcquisitionError(f'cannot read accepted record {path}: {exc}') from exc
        if not isinstance(record, dict) or record.get('schema_version') != ACCEPTED_SCHEMA:
            raise AcquisitionError(f'accepted record {path} has an invalid schema')
        _assert_no_label_fields(record, f'accepted-record:{path.name}')
        paper = record.get('paper') or {}
        paper_id = paper.get('id')
        if paper_id is None or path.stem != str(paper_id):
            raise AcquisitionError(
                f'accepted record {path} does not match its paper id')
        records[str(paper_id)] = record
    return records


class _CollisionIndex:
    def __init__(self, records):
        self.by_work = defaultdict(list)
        self.by_text = defaultdict(list)
        self.by_whitespace = defaultdict(list)
        for record in records.values():
            self.add(record)

    def _title_key(self, record):
        try:
            return normalize_title(record['paper']['title'])
        except Exception:
            return record['paper']['title']

    def add(self, record):
        identity = record.get('identity', {}).get('candidate', {})
        paper = record.get('paper', {})
        abstract = record.get('abstract', {})
        work_id = identity.get('work_id')
        if work_id:
            self.by_work[str(work_id)].append((self._title_key(record), paper['id']))
        if abstract.get('sha256'):
            self.by_text[abstract['sha256']].append((self._title_key(record), paper['id']))
        if abstract.get('whitespace_sha256'):
            self.by_whitespace[abstract['whitespace_sha256']].append(
                (self._title_key(record), paper['id']))

    def check(self, record):
        identity = record.get('identity', {}).get('candidate', {})
        paper = record['paper']
        abstract = record['abstract']
        title = self._title_key(record)
        for table, key, reason in (
                (self.by_work, str(identity.get('work_id')), 'cross-title-work-reuse'),
                (self.by_text, abstract.get('sha256'), 'cross-title-abstract-reuse'),
                (self.by_whitespace, abstract.get('whitespace_sha256'),
                 'cross-title-whitespace-reuse')):
            if not key or key == 'None':
                continue
            for existing_title, existing_id in table.get(key, ()):
                if existing_title != title:
                    return {
                        'reason': reason,
                        'related_ids': sorted([existing_id, paper['id']]),
                    }
        return None


def _query_provenance(unit):
    kind = unit.get('source_kind')
    meta = unit.get('query_meta') or {}
    if kind == 's2-batch':
        return {'batch_kinds': meta.get('batch_kinds'),
                'batch_size': len(meta.get('ids') or [])}
    if kind == 's2-title-year':
        return {'query': meta.get('query'), 'year': meta.get('year')}
    if kind == 'openalex-doi':
        return {'doi': meta.get('doi'),
                **({'identifier_bridge': meta['identifier_bridge']}
                   if meta.get('identifier_bridge') else {})}
    if kind == 'openalex-work-id':
        return {'work_ids': meta.get('work_ids'),
                'per_page': meta.get('per_page'),
                'references': meta.get('references')}
    if kind in ('openalex-title-year', 'openalex-title'):
        return {'route': meta.get('route'), 'year': meta.get('year')}
    return {'kind': kind}


def _record_entry(unit, lookup, work, error, truncated, out_dir):
    return {
        'source': unit['source'],
        'kind': lookup['kind'],
        'lookup': lookup.get('lookup'),
        'work': work,
        'error': error,
        'truncated': bool(truncated),
        'request_id': unit['request_id'],
        'response_file': _response_file(Path(out_dir), unit['request_id']),
        'response_checksum': unit['checksum'],
        'response_body_sha256': unit.get('body_sha256'),
        'response_url': unit.get('url'),
        'response_status': unit.get('status'),
        'retrieved_at': unit.get('retrieved_at'),
        'access_mode': unit.get('access_mode'),
        'query_meta': _query_provenance(unit),
    }


def results_for_unit(unit):
    """Yield ``(lookup, work, error, truncated)`` for every requested lookup."""
    kind = unit.get('source_kind') or unit.get('kind')
    if kind == 's2-batch':
        body, error = _parse_s2_batch(unit)
        for index, lookup in enumerate(unit.get('lookups', [])):
            if error is not None or body is None:
                yield lookup, None, error, False
            else:
                yield lookup, body[index], None, False
        return
    if kind == 's2-title-year':
        data, truncated, error = _parse_s2_search(unit)
        lookup = unit['lookups'][0]
        if error is not None or data is None:
            yield lookup, None, error, truncated
        else:
            # A search returns a list; expose every candidate as its own entry.
            for work in data:
                yield lookup, work, None, truncated
        return
    if kind == 'openalex-doi':
        work, error = _parse_openalex_single(unit)
        yield unit['lookups'][0], work, error, False
        return
    if kind == 'openalex-work-id':
        yield from _work_id_results(unit)
        return
    if kind in ('openalex-title-year', 'openalex-title'):
        data, truncated, error = _parse_openalex_search(unit)
        lookup = unit['lookups'][0]
        if error is not None or data is None:
            yield lookup, None, error, truncated
        else:
            for work in data:
                yield lookup, work, None, truncated
        return
    raise AcquisitionError(f'unknown response unit kind {kind!r}')


def _unit_index(units):
    index = defaultdict(list)
    for path, unit in units:
        for lookup in unit.get('lookups', []):
            paper_id = lookup.get('paper_id')
            kind = lookup.get('kind')
            if isinstance(paper_id, str) and isinstance(kind, str):
                index[(unit['source'], paper_id, kind)].append((path, unit))
    return index


def _unit_stop(unit):
    if unit.get('stop_reason'):
        return unit['stop_reason']
    status = unit.get('status')
    if status in STOP_STATUSES:
        return STOP_STATUSES[status]
    if unit.get('transport_error'):
        return 'transport-failure'
    return None


def _expected_lookup(paper, kind):
    if kind == 's2-paperhash':
        return paper.get('_s2_paperhash')
    if kind == 's2-doi':
        return paper.get('_doi_normalized')
    if kind == 's2-title-year':
        return sha256_text(_s2_search_query(paper['title'])) if paper.get('title') else None
    if kind == 'openalex-doi':
        return paper.get('_doi_normalized')
    if kind == 'openalex-work-id':
        return paper.get('_openalex_work_id')
    if kind in ('openalex-title-year', 'openalex-title'):
        return None  # query key is validated by the stored request URL
    return None


def _stored_lookup_matches(paper, lookup, unit=None):
    kind = lookup.get('kind')
    if kind == 'openalex-work-id':
        # A cached batch unit is valid only for the exact paper->id hint this
        # run validated; absent or changed hints make the unit stale.
        expected = normalize_openalex_work_id(paper.get('_openalex_work_id'))
        if expected is None:
            return False
        return normalize_openalex_work_id(lookup.get('lookup')) == expected
    if kind in ('openalex-title-year', 'openalex-title') and unit is not None:
        meta = unit.get('query_meta') or {}
        expected_title = sha256_text(' '.join(paper['title'].split()))
        if meta.get('title_sha256') not in (None, expected_title):
            return False
        expected_year = paper.get('year') if isinstance(paper.get('year'), int) else None
        if meta.get('year') not in (None, expected_year):
            return False
        return True
    expected = _expected_lookup(paper, kind)
    if expected is None:
        return True
    return lookup.get('lookup') == expected


def _has_matching_unit(units_index, source, paper, kind):
    for _, unit in units_index.get((source, paper['id'], kind), ()):
        lookup = next((value for value in unit.get('lookups', [])
                       if value.get('paper_id') == paper['id']
                       and value.get('kind') == kind), None)
        if lookup is not None and _stored_lookup_matches(paper, lookup, unit):
            return True
    return False


def _run_unit(unit, papers_by_id, states, collisions, config, out_dir,
              commit=True, reused=False):
    """Apply one response unit's results to per-paper state and accept winners."""
    groups = []
    for lookup, work, error, truncated in results_for_unit(unit):
        if groups and groups[-1][0] == lookup:
            groups[-1][1].append(work)
            if error is not None:
                groups[-1][2].append(error)
        else:
            groups.append([lookup, [work] if work is not None else [],
                           [error] if error is not None else [], bool(truncated)])
    new_accepted = []
    for lookup, works, errors, truncated in groups:
        paper_id = lookup.get('paper_id')
        paper = papers_by_id.get(paper_id)
        if paper is None:
            continue
        state = states[paper_id]
        if state['final_status'] in ('accepted', 'already_accepted'):
            continue
        if not _stored_lookup_matches(paper, lookup, unit):
            state['attempts'].append({
                'source': unit['source'],
                'kind': lookup.get('kind'),
                'lookup': lookup.get('lookup'),
                'request_id': unit['request_id'],
                'response_file': _response_file(out_dir, unit['request_id']),
                'http_status': unit.get('status'),
                'outcome': 'stale-unit-metadata-mismatch',
                'reused': reused,
            })
            continue
        error = errors[0] if errors else None
        state['attempts'].append({
            'source': unit['source'],
            'kind': lookup.get('kind'),
            'lookup': lookup.get('lookup'),
            'request_id': unit['request_id'],
            'response_file': _response_file(out_dir, unit['request_id']),
            'http_status': unit.get('status'),
            'outcome': (error if error else
                        ('result-null' if not works else 'result-observed')),
            'candidates': len(works),
            'reused': reused,
        })
        if not works:
            if error is not None:
                state['source_errors'].append(error)
            continue
        for work in works:
            state['results'].append(
                _record_entry(unit, lookup, work, None, truncated, out_dir))
        evaluation = _evaluate_candidates_for_paper(
            paper, state['results'], config)
        state['evaluation'] = evaluation
        if evaluation['status'] != 'accepted-candidate':
            continue
        record = _accepted_record(out_dir, paper, evaluation, config)
        collision = collisions.check(record)
        if collision is not None:
            state['final_status'] = 'rejected'
            state['final_reason'] = collision['reason']
            state['related_ids'] = collision['related_ids']
            continue
        path = _accepted_path(out_dir, paper_id)
        if path.exists():
            state['final_status'] = 'already_accepted'
            state['final_reason'] = None
            continue
        if not commit:
            state['final_status'] = 'would_accept'
            state['final_reason'] = None
            continue
        _write_exclusive_json(path, record)
        collisions.add(record)
        state['final_status'] = 'accepted'
        state['final_reason'] = None
        state['accepted_work_id'] = record['identity']['candidate']['work_id']
        state['abstract_sha256'] = record['abstract']['sha256']
        state['accepted_source'] = record['source']['source_id']
        new_accepted.append(record)
    return new_accepted


def _execute_spec(spec, budget, transport, out_dir, use_env_keys, environ,
                  timeout):
    if not budget.can_start():
        return None
    request_id = _request_id(spec)
    path = _unit_path(out_dir, request_id)
    if path.exists():
        unit = json.loads(path.read_text(encoding='utf-8'))
        if unit.get('checksum') != unit_checksum(unit):
            raise AcquisitionError(f'cached response unit checksum mismatch: {path}')
        return unit
    try:
        budget.wait()
    except AcquisitionError:
        return None
    headers, access_mode, secret = _headers_for(spec.source, use_env_keys, environ)
    if spec.method == 'POST':
        headers['Content-Type'] = 'application/json'
    body_bytes = (canonical(spec.body).encode('utf-8')
                  if spec.body is not None else None)
    budget.consume()
    started = now_utc()
    transport_error = None
    response = None
    try:
        response = transport.request(spec.method, spec.url, body_bytes,
                                     headers, timeout)
    except TransportError as exc:
        transport_error = _sanitize(str(exc), secret)
    except Exception as exc:  # never leak a credential in an unexpected failure
        transport_error = _sanitize(
            f'transport failure: {type(exc).__name__}: {exc}', secret)
    elapsed = response.elapsed_seconds if response is not None else None
    if response is None:
        unit = {
            'schema_version': UNIT_SCHEMA,
            'kind': 'metadata-acquisition-response-unit',
            'request_id': request_id,
            'source': spec.source,
            'source_kind': spec.kind,
            'method': spec.method,
            'url': spec.url,
            'request_body': spec.body,
            'request_fields': list(spec.fields),
            'lookups': list(spec.lookups),
            'query_meta': spec.query_meta,
            'access_mode': access_mode,
            'status': None,
            'response_headers': {},
            'body_sha256': None,
            'source_body_sha256': None,
            'redacted': False,
            'body': None,
            'body_text': None,
            'body_base64': None,
            'parse_error': None,
            'transport_error': transport_error,
            'retrieved_at': started,
            'elapsed_seconds': elapsed,
        }
        unit['stop_reason'] = 'transport-failure'
    else:
        raw = response.body
        source_sha = sha256_bytes(raw)
        redacted = bool(secret and secret.encode('utf-8') in raw)
        body_bytes_out = raw.replace(secret.encode('utf-8'), b'[REDACTED]') if redacted else raw
        body_sha = sha256_bytes(body_bytes_out)
        body_text = None
        body = None
        body_base64 = None
        parse_error = None
        try:
            body_text = body_bytes_out.decode('utf-8')
        except UnicodeDecodeError:
            body_base64 = base64.b64encode(body_bytes_out).decode('ascii')
            parse_error = 'body-not-utf8'
        if body_text is not None:
            if redacted:
                body_text = _sanitize(body_text, secret)
            try:
                body = json.loads(body_text)
            except json.JSONDecodeError:
                parse_error = 'body-not-json'
        response_headers = {}
        for key, value in response.headers.items():
            lowered = key.lower()
            if lowered in STORED_HEADERS:
                response_headers[lowered] = _sanitize(str(value), secret)
        status = response.status
        stop_reason = STOP_STATUSES.get(status)
        if stop_reason is None and isinstance(body_text, str):
            lowered = body_text.casefold()
            if status == 400 and ('rate limit' in lowered or 'quota' in lowered
                                  or 'too many requests' in lowered):
                stop_reason = 'http-400-rate-limit'
            elif status in (401, 403) or 'invalid api key' in lowered:
                stop_reason = f'http-{status}-auth'
        if stop_reason is None and isinstance(status, int) and 500 <= status < 600:
            stop_reason = f'http-{status}-server'
        unit = {
            'schema_version': UNIT_SCHEMA,
            'kind': 'metadata-acquisition-response-unit',
            'request_id': request_id,
            'source': spec.source,
            'source_kind': spec.kind,
            'method': spec.method,
            'url': spec.url,
            'request_body': spec.body,
            'request_fields': list(spec.fields),
            'lookups': list(spec.lookups),
            'query_meta': spec.query_meta,
            'access_mode': access_mode,
            'status': status,
            'response_headers': response_headers,
            'body_sha256': body_sha,
            'source_body_sha256': source_sha,
            'redacted': redacted,
            'body': body,
            'body_text': body_text if body is None else None,
            'body_base64': body_base64,
            'parse_error': parse_error,
            'transport_error': None,
            'retrieved_at': now_utc(),
            'elapsed_seconds': elapsed,
            'stop_reason': stop_reason,
        }
    unit['checksum'] = unit_checksum(unit)
    _write_exclusive_json(path, unit)
    unit['_fresh'] = True
    return unit


def _queue_summary(ordered):
    return {
        'order': [item['paper']['id'] for item in ordered],
        'reasons': {
            item['paper']['id']: {
                'queue_rank': item['queue_rank'],
                'prior_state': item['prior_state'],
                'prior_rank': item['prior_rank'],
                'identifier_class': item['identifier_class'],
                'title_class': item['title_class'],
                's2_paperhash': item['s2_paperhash'],
                'doi_valid': item['doi_valid'],
                'reasons': item['reasons'],
            } for item in ordered
        },
    }


def _coverage_counts(records):
    by_dataset = Counter()
    by_venue = Counter()
    by_year = Counter()
    for record in records.values():
        paper = record.get('paper', {})
        by_dataset[str(paper.get('dataset', 'unknown'))] += 1
        by_venue[str(paper.get('venue', ''))] += 1
        by_year[str(paper.get('year'))] += 1
    return {
        'accepted_by_dataset': dict(sorted(by_dataset.items())),
        'accepted_by_venue': dict(sorted(by_venue.items())),
        'accepted_by_year': dict(sorted(by_year.items())),
    }


def _final_reason(state):
    if state.get('final_status') in ('accepted', 'already_accepted', 'would_accept'):
        return None
    evaluation = state.get('evaluation') or {}
    if evaluation.get('status') == 'matched-no-usable-abstract':
        return evaluation.get('abstract_reason') or 'source-abstract-missing'
    if evaluation.get('status') == 'ambiguous-identity':
        return 'ambiguous-identity'
    if evaluation.get('status') == 'identity-rejected':
        return 'identity-rejected:' + str(evaluation.get('failure_reason'))
    if evaluation.get('status') == 'accepted-candidate' and not state.get('final_status'):
        return 'not-written'
    if state.get('final_reason'):
        return state['final_reason']
    if state.get('attempts') and not state.get('evaluation'):
        if state.get('source_errors'):
            return 'source-error:' + state['source_errors'][-1]
        return 'source-not-found'
    if state.get('source_errors'):
        return 'source-error:' + state['source_errors'][-1]
    if state.get('attempts'):
        return 'no-usable-source-result'
    if state.get('not_attempted_reason'):
        return state['not_attempted_reason']
    return 'not-attempted'


def _verified_identifier_bridge(state, paper):
    """Use a matched S2 work's DOI as a query hint, never rewrite input metadata."""
    evaluation = state.get('evaluation') or {}
    if evaluation.get('status') != 'matched-no-usable-abstract':
        return None
    chosen = evaluation['chosen']
    candidate = chosen['candidate']
    acquisition = candidate['_acquisition']
    paper_hash = _paper_s2_hash(paper)
    if (not paper_hash or acquisition['source'] != 'semantic-scholar'
            or acquisition['kind'] != 's2-paperhash'
            or candidate['work_id'] != paper_hash):
        return None
    doi = normalize_doi(candidate.get('doi') or '')
    if not doi['valid']:
        return None
    return {'source': 'semantic-scholar', 'work_id': paper_hash,
            'doi': doi['normalized'], 'request_id': acquisition['request_id'],
            'response_checksum': acquisition['response_checksum'],
            'response_file': acquisition['response_file']}


def acquire(audit_path, out_dir, *, limit=10, max_papers=500, batch_size=500,
            rate=1.0, timeout=15.0, max_seconds=120.0, use_env_keys=False,
            resume_after_stop=False, transport=None, clock=time.monotonic,
            sleeper=time.sleep, environ=None, dry_run=False, provider='all',
            openalex_route='auto', references_path=None):
    """Run one bounded acquisition pass and return its summary document.

    ``openalex_route`` selects which OpenAlex discovery phase may issue *new*
    requests: ``auto`` keeps the historical DOI-then-title order, ``title``
    skips the DOI phase, and ``work-id`` uses validated work-id hints from
    ``references_path`` (default ``artifacts/goal3/references.json``).  An
    explicit route runs its phase before provider-wide default stages so a
    small request budget reaches it first; cached units are still reused under
    every mode.
    """
    if provider not in ('all', 'semantic-scholar', 'openalex'):
        raise AcquisitionError('unknown metadata provider')
    if openalex_route not in OPENALEX_ROUTES:
        raise AcquisitionError(
            f'unknown OpenAlex route {openalex_route!r}; expected one of '
            f'{", ".join(OPENALEX_ROUTES)}')
    if openalex_route != 'auto' and provider == 'semantic-scholar':
        raise AcquisitionError(
            'an explicit OpenAlex route requires the openalex provider')
    if not (1 <= batch_size <= S2_BATCH_LIMIT):
        raise AcquisitionError(
            f'batch_size must be in [1, {S2_BATCH_LIMIT}]')
    if not (1 <= timeout <= 15):
        raise AcquisitionError('timeout must be in [1, 15] seconds')
    if max_papers <= 0:
        raise AcquisitionError('max_papers must be positive')
    audit = load_audit(audit_path)
    document = audit['document']
    pending_priority = document.get('pending_priority')
    recovered_ids = set(audit['recovered_ids'])
    pending = [paper for paper in audit['pending']
               if paper['id'] not in recovered_ids]
    ordered = order_pending(pending, pending_priority)
    selected = ordered[:max_papers]
    s2_selected = selected if provider != 'openalex' else ()
    openalex_selected = selected if provider != 'semantic-scholar' else ()
    papers_by_id = {item['paper']['id']: item['paper'] for item in selected}

    config = protocol_defaults()
    out_dir = Path(out_dir)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AcquisitionError(f'cannot create output directory {out_dir}: {exc}') from exc
    existing_units = load_response_units(out_dir)
    existing_accepted = load_accepted_records(out_dir)
    units_index = _unit_index(existing_units)
    collisions = _CollisionIndex(existing_accepted)

    states = {}
    for item in selected:
        paper = item['paper']
        paper['_s2_paperhash'] = item['s2_paperhash']
        paper['_doi_normalized'] = item['doi_normalized']
        paper['_title_class'] = item['title_class']
        prior = existing_accepted.get(paper['id'])
        if prior is not None and not _accepted_metadata_matches(prior, paper):
            raise AcquisitionError(
                f'accepted record for {paper["id"]} conflicts with audit metadata')
        states[paper['id']] = {
            'paper': paper,
            'ordered': item,
            'results': [],
            'attempts': [],
            'source_errors': [],
            'evaluation': None,
            'final_status': 'already_accepted' if prior else None,
            'final_reason': None,
            'not_attempted_reason': None,
            'accepted_work_id': (prior or {}).get('identity', {}).get(
                'candidate', {}).get('work_id'),
            'abstract_sha256': (prior or {}).get('abstract', {}).get('sha256'),
            'accepted_source': (prior or {}).get('source', {}).get('source_id'),
        }

    references = None
    work_id_hints = {}
    hint_counts = Counter()
    if openalex_route == 'work-id':
        cache_path = (Path(references_path) if references_path is not None
                      else DEFAULT_REFERENCES_PATH)
        references = load_references_cache(cache_path)
        work_id_hints = build_openalex_work_id_hints(
            [item['paper'] for item in selected], references)
        for paper_id, hint in work_id_hints.items():
            state = states[paper_id]
            state['work_id_hint'] = hint
            hint_counts[hint['status']] += 1
            if hint['status'] == 'valid':
                state['paper']['_openalex_work_id'] = hint['work_id']
            else:
                state['not_attempted_reason'] = (
                    f'not-attempted:work-id-hint:{hint["status"]}')

    budget = Budget(limit, max_seconds, rate, clock=clock, sleeper=sleeper)
    if transport is None:
        transport = HTTPTransport()
    environ = environ if environ is not None else os.environ

    reused_request_ids = set()
    prior_stops = []
    selected_ids = {paper_id for paper_id, state in states.items()
                    if state['final_status'] != 'already_accepted'}
    for path, unit in existing_units:
        stop = _unit_stop(unit)
        if not stop:
            continue
        lookup_ids = {lookup.get('paper_id')
                      for lookup in unit.get('lookups', [])}
        if not lookup_ids.intersection(selected_ids):
            continue
        prior_stops.append({'request_id': unit['request_id'],
                            'source': unit['source'],
                            'status': unit.get('status'),
                            'stop_reason': stop})

    stop_reason = None
    stop_detail = None
    requests_attempted = 0
    request_log = []

    # Reuse completed units before spending any budget.  A unit is applied at
    # most once, regardless of how many selected papers it covers.  Stage order
    # is explicit so a strong identifier result is evaluated before a weaker
    # title-search result from an earlier interrupted run.
    stage_order = {
        's2-batch': 0,
        'openalex-doi': 1,
        'openalex-work-id': 2,
        's2-title-year': 3,
        'openalex-title-year': 4,
        'openalex-title': 5,
    }
    work_id_bindings = []
    for path, unit in sorted(
            existing_units,
            key=lambda pair: (stage_order.get(pair[1].get('source_kind'), 9),
                              pair[1]['request_id'])):
        lookup_ids = {lookup.get('paper_id')
                      for lookup in unit.get('lookups', [])}
        if not lookup_ids.intersection(selected_ids):
            continue
        if unit.get('source_kind') == 'openalex-work-id':
            if openalex_route != 'work-id':
                continue
            work_id_bindings.append(binding_summary(unit))
        reused_request_ids.add(unit['request_id'])
        _run_unit(unit, papers_by_id, states, collisions, config, out_dir,
                  commit=not dry_run, reused=True)

    blocking_stops = [stop for stop in prior_stops
                      if provider == 'all' or stop['source'] == provider]
    if blocking_stops and not resume_after_stop:
        stop_reason = 'prior-stop-recorded'
        stop_detail = blocking_stops[0]['stop_reason']
    if dry_run:
        stop_reason = stop_reason or 'dry-run'
    if limit == 0:
        stop_reason = stop_reason or 'request-limit-zero'

    def apply_unit(unit):
        nonlocal stop_reason, stop_detail, requests_attempted
        fresh = unit.pop('_fresh', False)
        if fresh:
            requests_attempted += 1
        else:
            reused_request_ids.add(unit['request_id'])
        stop = _unit_stop(unit)
        if unit.get('source_kind') == 'openalex-work-id':
            work_id_bindings.append(binding_summary(unit))
        request_log.append({
            'request_id': unit['request_id'],
            'source': unit['source'],
            'kind': unit['source_kind'],
            'url': unit['url'],
            'http_status': unit.get('status'),
            'stop_reason': stop,
            'response_file': _response_file(out_dir, unit['request_id']),
            'body_sha256': unit.get('body_sha256'),
            'retrieved_at': unit.get('retrieved_at'),
            'reused': not fresh,
            'lookups': len(unit.get('lookups', [])),
        })
        _run_unit(unit, papers_by_id, states, collisions, config, out_dir,
                  commit=not dry_run, reused=not fresh)
        if stop:
            stop_reason = stop
            body = unit.get('body_text') or ''
            if not body and unit.get('body') is not None:
                body = canonical(unit['body'])
            stop_detail = str(body)[:500] if body else stop

    def run_s2_batch_stage():
        batch = []
        for item in s2_selected:
            paper = item['paper']
            state = states[paper['id']]
            if state['final_status'] in ('accepted', 'already_accepted'):
                continue
            if paper.get('_s2_paperhash'):
                kind = 's2-paperhash'
                lookup_value = paper['_s2_paperhash']
            elif paper.get('_doi_normalized'):
                kind = 's2-doi'
                lookup_value = paper['_doi_normalized']
            else:
                continue
            if _has_matching_unit(units_index, 'semantic-scholar', paper, kind):
                continue
            candidate = dict(paper)
            candidate['_batch_kind'] = kind
            candidate['_batch_lookup'] = lookup_value
            batch.append(candidate)
        for start in range(0, len(batch), batch_size):
            if stop_reason is not None or not budget.can_start():
                break
            chunk = batch[start:start + batch_size]
            spec = build_s2_batch_spec(chunk)
            unit = _execute_spec(spec, budget, transport, out_dir,
                                 use_env_keys, environ, timeout)
            if unit is None:
                break
            apply_unit(unit)

    def run_openalex_doi_stage():
        for item in sorted(openalex_selected, key=lambda item:
                           _verified_identifier_bridge(states[item['paper']['id']],
                                                       item['paper']) is None):
            if stop_reason is not None or not budget.can_start():
                break
            paper = item['paper']
            state = states[paper['id']]
            if state['final_status'] in ('accepted', 'already_accepted'):
                continue
            bridge = _verified_identifier_bridge(state, paper)
            if not paper.get('_doi_normalized') and bridge is None:
                continue
            if _has_matching_unit(units_index, 'openalex', paper, 'openalex-doi'):
                continue
            spec = build_openalex_doi_spec(paper, config, bridge=bridge)
            unit = _execute_spec(spec, budget, transport, out_dir,
                                 use_env_keys, environ, timeout)
            if unit is None:
                break
            apply_unit(unit)

    def run_openalex_work_id_stage():
        work_id_batch = []
        for item in openalex_selected:
            paper = item['paper']
            state = states[paper['id']]
            if state['final_status'] in ('accepted', 'already_accepted'):
                continue
            if not paper.get('_openalex_work_id'):
                continue
            if _has_matching_unit(units_index, 'openalex', paper,
                                  'openalex-work-id'):
                continue
            work_id_batch.append(paper)
        for start in range(0, len(work_id_batch), OPENALEX_WORK_ID_LIMIT):
            if stop_reason is not None or not budget.can_start():
                break
            chunk = work_id_batch[start:start + OPENALEX_WORK_ID_LIMIT]
            spec = build_openalex_work_id_spec(chunk, config, references)
            unit = _execute_spec(spec, budget, transport, out_dir,
                                 use_env_keys, environ, timeout)
            if unit is None:
                break
            apply_unit(unit)

    def run_s2_title_stage():
        for item in s2_selected:
            if stop_reason is not None or not budget.can_start():
                break
            paper = item['paper']
            state = states[paper['id']]
            if state['final_status'] in ('accepted', 'already_accepted'):
                continue
            if paper.get('_title_class') not in ('research', 'short'):
                continue
            if not paper.get('title').strip():
                continue
            if _has_matching_unit(units_index, 'semantic-scholar', paper,
                                  's2-title-year'):
                continue
            spec = build_s2_search_spec(paper)
            unit = _execute_spec(spec, budget, transport, out_dir,
                                 use_env_keys, environ, timeout)
            if unit is None:
                break
            apply_unit(unit)

    def run_openalex_title_stage():
        for item in openalex_selected:
            if stop_reason is not None or not budget.can_start():
                break
            paper = item['paper']
            state = states[paper['id']]
            if state['final_status'] in ('accepted', 'already_accepted'):
                continue
            if paper.get('_title_class') not in ('research', 'short'):
                continue
            if not paper.get('title').strip():
                continue
            kind = ('openalex-title-year' if isinstance(paper['year'], int)
                    else 'openalex-title')
            if _has_matching_unit(units_index, 'openalex', paper, kind):
                continue
            spec = build_openalex_title_spec(paper, config)
            unit = _execute_spec(spec, budget, transport, out_dir,
                                 use_env_keys, environ, timeout)
            if unit is None:
                break
            apply_unit(unit)

    if stop_reason is None:
        # An explicit OpenAlex route spends the finite budget on its own
        # phase before the provider-wide defaults; ``auto`` keeps the
        # historical S2 batch, DOI, S2 title, OpenAlex title order.
        if openalex_route == 'work-id':
            run_openalex_work_id_stage()
        elif openalex_route == 'title':
            run_openalex_title_stage()
        run_s2_batch_stage()
        if openalex_route == 'auto':
            run_openalex_doi_stage()
        run_s2_title_stage()
        if openalex_route == 'auto':
            run_openalex_title_stage()

    if stop_reason is None and not budget.can_start():
        stop_reason = 'budget-exhausted'

    # Resolve final statuses and remaining queue.
    accepted_after = load_accepted_records(out_dir)
    pending_remaining = []
    per_paper = []
    failures = Counter()
    for item in selected:
        paper = item['paper']
        state = states[paper['id']]
        if paper['id'] in accepted_after:
            state['final_status'] = ('already_accepted'
                                     if state['final_status'] == 'already_accepted'
                                     else 'accepted')
        elif state['final_status'] is None:
            if state['attempts']:
                state['final_status'] = 'rejected'
            else:
                if state.get('not_attempted_reason'):
                    pass
                elif stop_reason in ('prior-stop-recorded', 'dry-run',
                                     'request-limit-zero'):
                    state['not_attempted_reason'] = f'not-attempted:{stop_reason}'
                elif stop_reason and stop_reason != 'budget-exhausted':
                    state['not_attempted_reason'] = (
                        f'not-attempted:source-stopped:{stop_reason}')
                elif not budget.can_start():
                    state['not_attempted_reason'] = 'not-attempted:budget-exhausted'
                else:
                    state['not_attempted_reason'] = (
                        'not-attempted:no-queryable-identifier')
                state['final_status'] = 'not_attempted'
        reason = _final_reason(state)
        if state['final_status'] in ('accepted', 'already_accepted'):
            failures['accepted'] += 1
        elif state['final_status'] == 'would_accept':
            failures['would_accept'] += 1
            pending_remaining.append(six_fields(paper))
        else:
            failures[str(reason)] += 1
            pending_remaining.append(six_fields(paper))
        per_paper.append({
            'id': paper['id'],
            'queue_rank': item['queue_rank'],
            'status': state['final_status'],
            'reason': reason,
            'prior_state': item['prior_state'],
            'identifier_class': item['identifier_class'],
            'title_class': item['title_class'],
            'attempts': state['attempts'],
            'evaluation_status': (state['evaluation'] or {}).get('status'),
            'accepted_work_id': state.get('accepted_work_id'),
            'abstract_sha256': state.get('abstract_sha256'),
            'accepted_source': state.get('accepted_source'),
            'related_ids': state.get('related_ids'),
            'work_id_hint': (
                {'status': state['work_id_hint']['status'],
                 'work_id': state['work_id_hint']['work_id']}
                if state.get('work_id_hint') else None),
        })

    for item in ordered[len(selected):]:
        paper = item['paper']
        if paper['id'] in accepted_after:
            status, reason = 'already_accepted', None
            failures['accepted'] += 1
        else:
            status, reason = 'not_attempted', 'not-attempted:max-papers'
            failures[reason] += 1
            pending_remaining.append(six_fields(paper))
        per_paper.append({
            'id': paper['id'],
            'queue_rank': item['queue_rank'],
            'status': status,
            'reason': reason,
            'prior_state': item['prior_state'],
            'identifier_class': item['identifier_class'],
            'title_class': item['title_class'],
            'attempts': [],
            'evaluation_status': None,
            'accepted_work_id': None,
            'abstract_sha256': None,
            'accepted_source': None,
            'related_ids': None,
            'work_id_hint': None,
        })

    pending_remaining.sort(key=lambda item: _id_key(item['id']))
    accepted_counts = _coverage_counts(accepted_after)
    work_id_select_fields = list(config['source']['select_fields'])
    for field in OPENALEX_WORK_ID_EXTRA_FIELDS:
        if field not in work_id_select_fields:
            work_id_select_fields.append(field)
    summary = {
        'schema_version': SUMMARY_SCHEMA,
        'kind': 'label-free metadata acquisition summary',
        'protocol_version': ACQUISITION_VERSION,
        'created_utc': now_utc(),
        'inputs': {
            'audit': {
                'path': audit['path'],
                'sha256': audit['sha256'],
                'size_bytes': audit['size_bytes'],
                'schema_version': document.get('schema_version'),
                'kind': document.get('kind'),
                'created_utc': document.get('created_utc'),
                'pending_count': len(audit['pending']),
                'pending_after_recovery_exclusion': len(pending),
                'recovered_excluded_count': len(audit['pending']) - len(pending),
                'recovered_ids': list(audit['recovered_ids']),
                'recovery': audit['recovery'],
            },
            'baseline_snapshot': (document.get('inputs') or {}).get(
                'baseline_snapshot'),
            'datasets': (document.get('inputs') or {}).get('datasets'),
            'config': (document.get('inputs') or {}).get('config'),
            'openalex_references': (None if references is None else {
                'path': references['path'],
                'sha256': references['sha256'],
                'size_bytes': references['size_bytes'],
                'source': references['source'],
                'license': references['license'],
                'identities': len(references['identities']),
                'queries': len(references['queries']),
                'hint_status_counts': dict(sorted(hint_counts.items())),
            }),
        },
        'policy': {
            'provider': provider,
            'openalex_route': openalex_route,
            'matching_policy': MATCH_POLICY,
            'content_policy_version': CONTENT_VERSION,
            'adapter_version': ADAPTER_VERSION,
            'ordering': ('prior_state:unqueried first; then research title '
                         'before short/proceedings; paperhash/DOI before '
                         'title-only; deterministic paper id tie-break'),
            'prior_state_rank': PRIOR_STATE_RANK,
            's2_batch_limit': S2_BATCH_LIMIT,
            's2_search_limit': S2_SEARCH_LIMIT,
            's2_fields': list(S2_FIELDS),
            'openalex_select_fields': list(config['source']['select_fields']),
            'openalex_work_id_limit': OPENALEX_WORK_ID_LIMIT,
            'openalex_work_id_select_fields': work_id_select_fields,
            'openalex_work_id_extra_fields': list(OPENALEX_WORK_ID_EXTRA_FIELDS),
            'rate_limit_requests_per_second': rate,
            'request_timeout_seconds': timeout,
            'overall_budget_seconds': max_seconds,
            'max_papers': max_papers,
            'batch_size': batch_size,
            'anonymous_first': not use_env_keys,
            'access_mode_policy': ('environment API key if present'
                                   if use_env_keys else 'anonymous only'),
            'use_env_keys': bool(use_env_keys),
            'billing_activation': False,
            'paid_endpoints_used': False,
            'external_llm_used': False,
            'labels_read': False,
        },
        'run': {
            'limit': limit,
            'requests_attempted': requests_attempted,
            'requests_reused': len(reused_request_ids),
            'reused_request_ids': sorted(reused_request_ids),
            'response_units_total': len(existing_units) + requests_attempted,
            'papers_selected': len(selected),
            'papers_with_attempts': sum(
                1 for item in selected
                if states[item['paper']['id']]['attempts']),
            'batch_ids_requested': sum(
                entry['lookups'] for entry in request_log
                if entry['kind'] == 's2-batch' and not entry['reused']),
            'budget_remaining': budget.remaining,
            'elapsed_seconds': round(budget.clock() - budget.started, 3),
            'stop_reason': stop_reason,
            'stop_detail': stop_detail,
            'prior_stops': prior_stops,
            'request_log': request_log,
            'work_id_bindings': work_id_bindings,
        },
        'accepted_count': len(accepted_after),
        'new_accepted_count': sum(
            1 for record in accepted_after.values()
            if record['paper']['id'] not in existing_accepted),
        'accepted_by_source': dict(sorted(Counter(
            record['source']['source_id']
            for record in accepted_after.values()).items())),
        **accepted_counts,
        'pending_input_count': len(pending),
        'recovered_excluded_count': len(audit['pending']) - len(pending),
        'audit_pending_count': len(audit['pending']),
        'pending_remaining_count': len(pending_remaining),
        'pending_remaining': pending_remaining,
        'per_paper': per_paper,
        'failure_counts': dict(sorted(failures.items())),
        'queue': _queue_summary(ordered),
        'baseline_coverage': document.get('coverage'),
        'baseline_statuses': document.get('statuses'),
        'baseline_missingness': document.get('missingness'),
        'baseline_source_provenance': document.get('source_provenance'),
        'baseline_s2_provenance': document.get('s2_provenance'),
        'baseline_source_fingerprints': document.get('source_fingerprints'),
        'source_provenance': SOURCE_DOCUMENTATION,
        'notes': [
            'Only the pending label-free metadata gap is queried.',
            'Identity uses the established abstract-match-v1 rules; ambiguous '
            'or conflicting DOI/title/year/venue/author results are rejected. '
            'Paper-hash equality is enforced only inside the Semantic Scholar '
            'namespace.',
            'Work-id hints are validated against the current audit id/title, '
            'recorded as provenance and bound by exact returned work id; they '
            'never substitute for returned-work identity evidence.',
            'Semantic Scholar abstract text is not asserted CC0; provider '
            'licensing and third-party rights remain recorded as uncertain.',
            'OpenAlex data is stated as CC0, but abstract-text provenance is '
            'not independently verified here.',
            'Coverage improvement does not guarantee model performance.',
            'No ratings, labels, paid text classifiers, full-text paywalls or '
            'external LLM generated content were used.',
        ],
    }
    _assert_no_label_fields(summary, 'summary')
    _replace_json(out_dir / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Bounded label-free abstract recovery from public metadata.')
    parser.add_argument('--input', required=True,
                        help='metadata-audit.json produced by the audit worker')
    parser.add_argument('--out', required=True,
                        help='new acquisition directory (never the baseline)')
    parser.add_argument('--provider', choices=('all', 'semantic-scholar', 'openalex'),
                        default='all', help='query only the selected public provider')
    parser.add_argument('--openalex-route', choices=OPENALEX_ROUTES,
                        default='auto',
                        help='OpenAlex new-request route: auto keeps the '
                             'historical DOI-then-title order, title skips the '
                             'DOI phase, work-id uses validated cached OpenAlex '
                             'ids (default: auto)')
    parser.add_argument('--references',
                        help='OpenAlex work-id hint cache for --openalex-route '
                             'work-id (default: artifacts/goal3/references.json)')
    parser.add_argument('--limit', type=int, default=10,
                        help='maximum new HTTP requests this run (default 10)')
    parser.add_argument('--max-papers', type=int, default=500,
                        help='maximum pending papers considered this run')
    parser.add_argument('--batch-size', type=int, default=S2_BATCH_LIMIT,
                        help=f'Semantic Scholar batch size (<= {S2_BATCH_LIMIT})')
    parser.add_argument('--rate', type=float, default=1.0,
                        help='requests per second (0 < rate <= 1)')
    parser.add_argument('--timeout', type=float, default=15.0,
                        help='per-request timeout seconds (<= 15)')
    parser.add_argument('--max-seconds', type=float, default=120.0,
                        help='finite overall wall-clock budget')
    parser.add_argument('--use-env-keys', action='store_true',
                        help='send existing provider keys from env anonymously '
                             'first; keys are never persisted')
    parser.add_argument('--resume-after-stop', action='store_true',
                        help='allow new requests after a previously recorded '
                             '429/auth/paywall stop; recorded units are not retried')
    parser.add_argument('--dry-run', action='store_true',
                        help='plan/reuse only; make no new HTTP requests')
    args = parser.parse_args(argv)
    try:
        summary = acquire(
            args.input, args.out, limit=args.limit,
            max_papers=args.max_papers, batch_size=args.batch_size,
            rate=args.rate, timeout=args.timeout, max_seconds=args.max_seconds,
            use_env_keys=args.use_env_keys,
            resume_after_stop=args.resume_after_stop, dry_run=args.dry_run,
            provider=args.provider, openalex_route=args.openalex_route,
            references_path=args.references)
    except AcquisitionError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    print(json.dumps({
        'accepted_count': summary['accepted_count'],
        'new_accepted_count': summary['new_accepted_count'],
        'pending_remaining_count': summary['pending_remaining_count'],
        'requests_attempted': summary['run']['requests_attempted'],
        'requests_reused': summary['run']['requests_reused'],
        'stop_reason': summary['run']['stop_reason'],
        'summary': str(Path(args.out) / 'summary.json'),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
