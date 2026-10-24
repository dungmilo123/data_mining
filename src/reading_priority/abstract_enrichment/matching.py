"""Deterministic DOI/title candidate planning and conservative match rules.

DOI is only a discovery hint.  Every candidate is checked independently against
the input title, year, venue and authors.  Search ranking is never confidence,
and no label or test relevance enters these rules.
"""
from __future__ import annotations

import html
import re
import unicodedata
from urllib.parse import quote, unquote, urlsplit

from ..splits import fingerprint
from .config import (ADAPTER_VERSION, MATCH_NORMALIZATION, MATCH_POLICY,
                     EnrichmentError)

_DOI = re.compile(r'^10\.\d{4,9}/\S+$')
_DOI_PREFIX = re.compile(r'^doi:\s*', re.IGNORECASE)
_DOI_RESOLVER = re.compile(r'^(?:https?://)?(?:dx\.)?doi\.org/(.+)$', re.IGNORECASE)
_URL = re.compile(r'^[a-z][a-z0-9+.-]*://', re.IGNORECASE)
_SPACE = re.compile(r'\s+')


def decode_title(text):
    """One versioned HTML-entity decode step for matching only."""
    return html.unescape(text)


def normalize_title(text):
    text = decode_title(text)
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'[^\w\s]', ' ', text)
    normalized = ' '.join(text.split())
    if not normalized:
        raise EnrichmentError(f'empty normalized title: {text!r}')
    return normalized


def normalize_name(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'[^\w\s]', ' ', text)
    return ' '.join(text.split())


def normalize_venue(value, config):
    """Exact normalized alias equality; substrings are never venue matches."""
    normalized = normalize_name(value)
    if not normalized:
        return None
    aliases = config['matching']['venue_aliases']
    for venue, names in aliases.items():
        if normalized in {normalize_name(name) for name in names}:
            return venue
    return None


def normalize_doi(value):
    """Validate and normalize a DOI token or DOI-resolver URL.

    Arbitrary URLs are never followed.  The original value is retained.
    """
    original = value if isinstance(value, str) else ''
    token = original.strip()
    result = {'input': original, 'normalized': None, 'valid': False,
              'kind': 'invalid', 'reason': None}
    if not token:
        result['reason'] = 'empty-doi'
        return result
    if token.startswith('<') and token.endswith('>'):
        token = token[1:-1].strip()
    match = _DOI_RESOLVER.match(token)
    if match:
        token = unquote(match.group(1).strip())
        result['kind'] = 'resolver'
    else:
        prefix = _DOI_PREFIX.match(token)
        if prefix:
            token = token[prefix.end():].strip()
            result['kind'] = 'doi-prefix'
        elif _URL.match(token):
            result['reason'] = 'non-doi-url'
            return result
        else:
            result['kind'] = 'doi'
    token = token.strip().strip('<>')
    if not token or any(character.isspace() for character in token):
        result['reason'] = 'whitespace-or-empty'
        return result
    if not _DOI.fullmatch(token):
        result['reason'] = 'malformed-doi'
        return result
    prefix, suffix = token.split('/', 1)
    normalized = f'{prefix.casefold()}/{suffix.casefold()}'
    result['normalized'] = normalized
    result['valid'] = True
    result['reason'] = None
    return result


def escape_search_literal(text):
    """Percent-encode a literal for OpenAlex's filter parser.

    The API edge percent-decodes a filter value once before parsing it.  A
    literal comma therefore has to survive one extra decode: encode it as
    ``%252C`` (the decoded value is ``%2C``, which the parser then reads as a
    literal comma); a question mark is likewise ``%253F``.  Other reserved
    characters are encoded once.  This keeps
    punctuation out of the filter grammar instead of turning it into a query
    operator.
    """
    text = decode_title(text)
    text = _SPACE.sub(' ', text).strip()
    if not text:
        raise EnrichmentError('empty title search literal')
    return (quote(text, safe='')
            .replace('%2C', '%252C')
            .replace('%3F', '%253F'))


def split_authors(value):
    if not isinstance(value, str):
        return ()
    parts = re.split(r'\s*(?:;|\band\b|&)\s*', value)
    if len(parts) == 1:
        parts = value.split(',')
    return tuple(normalize_name(part) for part in parts if normalize_name(part))


def _paper_authors(paper):
    return split_authors(paper.get('authors', ''))


def _candidate_authors(candidate):
    return tuple(normalize_name(name) for name in candidate.get('authors', ())
                 if normalize_name(name))


def _title_tokens(title):
    return len(normalize_title(title).split())


def _work_id(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    for prefix in ('https://openalex.org/', 'http://openalex.org/'):
        if value.startswith(prefix):
            return value[len(prefix):]
    return value or None


def candidate_from_work(work):
    """Project only approved work fields into candidate evidence."""
    if not isinstance(work, dict):
        raise EnrichmentError('source candidate must be an object')
    work_id = _work_id(work.get('id'))
    title = work.get('display_name', work.get('title'))
    if not isinstance(title, str) or not title.strip():
        title = None
    authors = []
    for authorship in work.get('authorships') or ():
        author = authorship.get('author') if isinstance(authorship, dict) else None
        if isinstance(author, dict) and isinstance(author.get('display_name'), str):
            authors.append(author['display_name'])
    locations = []
    primary = work.get('primary_location')
    if isinstance(primary, dict):
        locations.append(primary)
    locations.extend(work.get('locations') or ())
    source_names = []
    for location in locations:
        if not isinstance(location, dict):
            continue
        source = location.get('source')
        if not isinstance(source, dict):
            continue
        for field in ('display_name', 'type', 'id'):
            value = source.get(field)
            if isinstance(value, str) and value.strip():
                source_names.append(value.strip())
    doi = normalize_doi(work.get('doi') or '')
    return {
        'work_id': work_id,
        'doi': doi['normalized'],
        'doi_input': work.get('doi'),
        'title': title,
        'normalized_title': normalize_title(title) if isinstance(title, str) and title.strip() else None,
        'year': work.get('publication_year'),
        'authors': authors,
        'source_names': source_names,
        'type': work.get('type'),
        'record_dates': {
            'publication_date': work.get('publication_date'),
            'created_date': work.get('created_date'),
            'updated_date': work.get('updated_date'),
        },
        'abstract_inverted_index': work.get('abstract_inverted_index'),
    }


def build_query(route, config):
    """Build an allowlisted OpenAlex URL and its canonical semantic query."""
    source = config['source']
    select = ','.join(source['select_fields'])
    if route['route'] == 'doi':
        if not route.get('doi_valid'):
            return None
        doi = route.get('doi_normalized') or route.get('doi')
        url = source['endpoints']['doi_singleton'].format(doi=quote(doi, safe='/'))
        semantic = {'endpoint': 'doi_singleton', 'doi': doi}
    elif route['route'] == 'title-year':
        url = source['endpoints']['title_year_search'].format(
            title=route['title_query'], year=route['year'], select=select)
        semantic = {'endpoint': 'title_year_search',
                    'title_literal_sha256': fingerprint(route['title_literal']),
                    'year': route['year'], 'select': source['select_fields']}
    elif route['route'] == 'title':
        url = source['endpoints']['title_search'].format(
            title=route['title_query'], select=select)
        semantic = {'endpoint': 'title_search',
                    'title_literal_sha256': fingerprint(route['title_literal']),
                    'select': source['select_fields']}
    else:
        raise EnrichmentError(f'unknown discovery route {route["route"]!r}')
    parts = urlsplit(url)
    allowed = set(source['allowed_hosts'])
    if parts.scheme != 'https' or parts.hostname not in allowed:
        raise EnrichmentError(f'query URL is outside the documented allowlist: {url}')
    key = fingerprint({
        'adapter_version': ADAPTER_VERSION,
        'policy': MATCH_POLICY,
        'url': url,
        'semantic': semantic,
    })
    return {'query_key': key, 'url': url, 'semantic': semantic,
            'route': route['route'], 'route_index': route['route_index']}


def plan_routes(paper, config):
    """Deterministic three-route plan; invalid DOIs are recorded, not queried."""
    doi = normalize_doi(paper.get('doi', ''))
    routes = [{
        'route': 'doi',
        'route_index': 0,
        'doi_input': doi['input'],
        'doi_normalized': doi['normalized'],
        'doi_valid': doi['valid'],
        'doi_kind': doi['kind'],
        'doi_invalid_reason': doi['reason'],
        'query': None,
    }]
    if doi['valid']:
        routes[0]['query'] = build_query(routes[0], config)
    literal = _SPACE.sub(' ', decode_title(paper.get('title', ''))).strip()
    escaped = escape_search_literal(paper.get('title', ''))
    for index, (route, year) in enumerate((('title-year', paper.get('year')),
                                           ('title', None)), start=1):
        item = {
            'route': route,
            'route_index': index,
            'title_literal': literal,
            'title_query': escaped,
            'year': year,
        }
        item['query'] = build_query(item, config)
        routes.append(item)
    if len(routes) != config['matching']['max_routes']:
        raise EnrichmentError('candidate planning must contain exactly three routes')
    return routes


def build_query_plan(manifest, config):
    """Map every label-free paper to its routes and unique logical queries."""
    papers = {}
    queries = {}
    for record in manifest['papers']:
        paper = {key: record[key] for key in (
            'id', 'title', 'venue', 'year', 'authors', 'doi')}
        routes = plan_routes(paper, config)
        plan_routes_out = []
        for route in routes:
            entry = {key: value for key, value in route.items() if key != 'query'}
            if route['query'] is not None:
                query = route['query']
                entry['query_key'] = query['query_key']
                queries.setdefault(query['query_key'], {
                    'query_key': query['query_key'],
                    'url': query['url'],
                    'route': query['route'],
                    'route_index': query['route_index'],
                    'semantic': query['semantic'],
                    'paper_ids': [],
                })['paper_ids'].append(record['id'])
            plan_routes_out.append(entry)
        papers[record['id']] = {'id': record['id'], 'routes': plan_routes_out}
    for query in queries.values():
        query['paper_ids'] = sorted(query['paper_ids'])
    return {
        'schema_version': 1,
        'kind': 'label-free acquisition query plan',
        'policy_version': MATCH_POLICY,
        'papers': dict(sorted(papers.items())),
        'queries': dict(sorted(queries.items())),
        'counts': {
            'papers': len(papers),
            'queries': len(queries),
            'doi_queries': sum(query['route'] == 'doi' for query in queries.values()),
            'title_year_queries': sum(query['route'] == 'title-year'
                                      for query in queries.values()),
            'title_queries': sum(query['route'] == 'title' for query in queries.values()),
        },
    }


def _venue_evidence(paper, candidate, config):
    input_venue = paper.get('venue') if paper.get('venue') in config['matching'][
        'venue_aliases'] else normalize_venue(paper.get('venue', ''), config)
    if input_venue is None:
        return 'missing', {'input': paper.get('venue'), 'source': []}
    matched, contradicted = set(), set()
    for name in candidate.get('source_names', ()):
        venue = normalize_venue(name, config)
        if venue == input_venue:
            matched.add(venue)
        elif venue is not None:
            contradicted.add(venue)
    if matched:
        return 'match', {'input': input_venue, 'matched': sorted(matched)}
    if contradicted:
        return 'contradiction', {'input': input_venue,
                                 'contradicted': sorted(contradicted)}
    return 'missing', {'input': input_venue, 'source': candidate.get('source_names', [])}


def _author_evidence(paper, candidate):
    expected = _paper_authors(paper)
    actual = _candidate_authors(candidate)
    if not expected or not actual:
        return 'missing', {'input_count': len(expected), 'source_count': len(actual),
                           'overlap': []}
    overlap = sorted(set(expected) & set(actual))
    if overlap:
        return 'match', {'overlap': overlap}
    return 'contradiction', {'input_count': len(expected), 'source_count': len(actual),
                             'overlap': []}


def _year_evidence(paper, candidate, offset):
    source_year = candidate.get('year')
    if not isinstance(source_year, int):
        return 'missing', None
    expected = paper.get('year')
    if source_year == expected:
        return 'exact', 0
    delta = source_year - expected
    if abs(delta) == offset:
        return 'offset', delta
    return 'mismatch', delta


def _candidate_evidence(paper, candidate, config):
    title_exact = (candidate.get('normalized_title') is not None
                   and candidate['normalized_title'] == normalize_title(paper['title']))
    year_status, year_delta = _year_evidence(
        paper, candidate, config['matching']['year_offset'])
    venue_status, venue_detail = _venue_evidence(paper, candidate, config)
    author_status, author_detail = _author_evidence(paper, candidate)
    doi = normalize_doi(paper.get('doi', ''))
    doi_exact = (doi['valid'] and candidate.get('doi') is not None
                 and candidate['doi'] == doi['normalized'])
    title_tokens = _title_tokens(paper['title'])
    contradiction = venue_status == 'contradiction' or author_status == 'contradiction'
    positive_context = venue_status == 'match' or author_status == 'match'
    short_title = title_tokens < config['matching']['title_min_tokens']
    short_title_ok = (not short_title or (venue_status == 'match'
                                          and author_status == 'match'))
    offset = config['matching']['year_offset']
    confidence = None
    reason = None
    if not short_title_ok:
        reason = 'short-title-without-both-corroborations'
    elif title_exact and year_status == 'exact' and not contradiction:
        if doi_exact:
            confidence = 'confirmed-doi-title-year'
        elif positive_context:
            confidence = 'confirmed-title-year-context'
        elif doi_exact:
            reason = 'doi-title-year-without-required-corroboration'
        else:
            reason = 'insufficient-context'
    elif (title_exact and year_status == 'offset'
          and abs(year_delta) == offset and venue_status == 'match'
          and author_status == 'match' and not contradiction):
        confidence = 'confirmed-title-year-offset'
    elif not title_exact:
        reason = 'fuzzy-or-different-title'
    elif year_status == 'offset':
        reason = 'year-offset-without-both-corroborations'
    elif year_status == 'mismatch':
        reason = 'year-mismatch'
    elif year_status == 'missing':
        reason = 'missing-source-year'
    elif contradiction:
        reason = 'venue-or-author-contradiction'
    return {
        'confidence_class': confidence,
        'eligible': confidence is not None,
        'reason': reason,
        'title_exact': title_exact,
        'title_tokens': title_tokens,
        'year_status': year_status,
        'year_delta': year_delta,
        'venue_status': venue_status,
        'venue_evidence': venue_detail,
        'author_status': author_status,
        'author_evidence': author_detail,
        'doi_exact': doi_exact,
        'doi_conflict': (doi['valid'] and candidate.get('doi') is not None
                         and not doi_exact),
        'contradiction': contradiction,
    }


def evaluate_candidates(paper, candidates, route_evidence, config):
    """Return a deterministic decision without relying on source ranking."""
    deduplicated = {}
    for candidate in candidates:
        work_id = candidate.get('work_id')
        if work_id is None:
            continue
        record = deduplicated.setdefault(work_id, {
            **candidate, 'routes': []})
        for route in candidate.get('routes', ()):
            if route not in record['routes']:
                record['routes'].append(route)
    evaluated = []
    for work_id in sorted(deduplicated):
        candidate = deduplicated[work_id]
        evidence = _candidate_evidence(paper, candidate, config)
        evaluated.append({**candidate, 'evidence': evidence})
    eligible = [item for item in evaluated if item['evidence']['eligible']]
    conflicts = {
        'doi_mismatch': sorted(item['work_id'] for item in evaluated
                               if item['evidence']['doi_conflict']),
        'year_offsets': {item['work_id']: item['evidence']['year_delta']
                         for item in evaluated
                         if item['evidence']['year_status'] == 'offset'},
        'venue_contradictions': sorted(item['work_id'] for item in evaluated
                                       if item['evidence']['venue_status'] == 'contradiction'),
        'author_contradictions': sorted(item['work_id'] for item in evaluated
                                        if item['evidence']['author_status'] == 'contradiction'),
        'truncated_routes': sorted({route['route'] for route in route_evidence
                                    if route.get('truncated')}),
    }
    if len({item['work_id'] for item in eligible}) > 1:
        return {
            'match_status': 'ambiguous',
            'confidence_class': None,
            'accepted_work_id': None,
            'failure_reason': 'multiple-eligible-candidates',
            'competing_work_ids': sorted(item['work_id'] for item in eligible),
            'candidates': evaluated,
            'conflicts': conflicts,
        }
    truncated = any(route.get('truncated') for route in route_evidence
                    if route.get('route') != 'doi')
    if len(eligible) == 1 and not (truncated and not any(
            item['routes'] and 'doi' in item['routes'] for item in eligible)):
        chosen = eligible[0]
        return {
            'match_status': 'confirmed',
            'confidence_class': chosen['evidence']['confidence_class'],
            'accepted_work_id': chosen['work_id'],
            'failure_reason': None,
            'competing_work_ids': [],
            'candidates': evaluated,
            'conflicts': conflicts,
            'evidence': chosen['evidence'],
        }
    if truncated and eligible:
        status, reason = 'candidate-only', 'truncated-search-blocks-uniqueness'
    elif truncated:
        status, reason = 'candidate-only', 'truncated-search-without-eligible-candidate'
    elif evaluated:
        status, reason = 'candidate-only', 'no-candidate-satisfies-acceptance-rules'
    else:
        status, reason = 'no-match', 'no-candidate-returned'
    return {
        'match_status': status,
        'confidence_class': None,
        'accepted_work_id': None,
        'failure_reason': reason,
        'competing_work_ids': [],
        'candidates': evaluated,
        'conflicts': conflicts,
    }
