#!/usr/bin/env python3
"""Bounded, label-free recovery of original abstracts from KR proceedings HTML.

The tool consumes the label-free goal metadata audit, selects only pending rows
whose venue is ``kr``, discovers matching paper pages on the official
``proceedings.kr.org`` site, and accepts a record only when all of the following
hold:

* the page is served over HTTPS by exactly ``proceedings.kr.org`` (no redirects,
  no PDF, no full-text and no third-party host are followed);
* the page has a canonical publisher URL in the ``/YYYY/N/`` shape;
* the page title, publication year, authors and DOI pass the established
  ``abstract-match-v1`` rules in ``reading_priority.abstract_enrichment``;
* the original ``Abstract`` section exists and passes the existing
  ``screen_content`` quality gates.

A genuine publisher page is the identity source.  Its canonical URL is the
record ``work_id``; the record is never presented as an OpenAlex or Semantic
Scholar work.  Missing archive, match or text stays missing: there is no
fallback to the truncated ``meta description``, no generated summary and no
PDF/full-text extraction.

Output layout is compatible with ``scripts/goal_metadata_corpus.py`` repeated
``--acquisition`` inputs:

* ``responses/<request_id>.json`` -- immutable acquisition unit schema 1 with the
  exact raw-body SHA256, URL, time and lookup provenance;
* ``accepted/<paper_id>.json`` -- accepted record schema 1 with the unchanged
  six metadata fields, full author list, original abstract and rights
  uncertainty;
* ``summary.json`` -- derived, replaceable run evidence.

All requests are anonymous, self-limited to at most one request per second and
bounded by a finite request count, a finite overall wall-clock budget and a
finite per-request timeout/body size.  HTTP 401/402/403/429/451 (and recorded
5xx/transport/redirect outcomes) stop the run immediately; recorded units are
never retried or overwritten.

Usage
-----
    python scripts/goal_metadata_kr.py \
        --input artifacts/goal3/metadata-audit.json \
        --out artifacts/goal3/metadata-acquisition-kr \
        --corpus artifacts/goal3/metadata-corpus-v2.json \
        --limit 40
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from html.parser import HTMLParser
import json
import math
import re
from pathlib import Path
import sys
import time
from urllib.parse import urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from reading_priority.abstract_enrichment.abstracts import (  # noqa: E402
    exact_fingerprint, screen_content, token_count, whitespace_fingerprint)
from reading_priority.abstract_enrichment.config import (  # noqa: E402
    CONTENT_VERSION, MATCH_POLICY, protocol_defaults)
from reading_priority.abstract_enrichment.matching import (  # noqa: E402
    evaluate_candidates, normalize_doi, normalize_title, normalize_venue)
from reading_priority.splits import fingerprint  # noqa: E402

import goal_metadata_acquire as acquisition  # noqa: E402

KR_VERSION = 'kr-proceedings-acquisition-v1'
SUMMARY_SCHEMA = 1
SOURCE_ID = 'publisher-kr'
KR_HOST = 'proceedings.kr.org'
KR_BASE = f'https://{KR_HOST}'
KR_RECONSTRUCTOR = 'kr-abstract-section-v1'

# Observed by the project maintainer (2026-10-30) on the public proceedings
# site.  The live pages remain authoritative; this tool never fetches a PDF,
# BibTeX endpoint, sitemap or robots file.  The recorded robots observation is
# only ``Sitemap: https://proceedings.kr.org/sitemap.xml``; no Disallow was
# observed, so the per-year index and paper HTML pages are used directly.
SOURCE_DOCUMENTATION = {
    'source_id': SOURCE_ID,
    'provider': ('Proceedings of the International Conference on Principles '
                 'of Knowledge Representation and Reasoning '
                 '(proceedings.kr.org)'),
    'base_url': KR_BASE,
    'observed_utc': '2026-10-30',
    'documents': {
        'year_index': {
            'url': f'{KR_BASE}/2020/',
            'role': ('per-year proceedings index; paper links use the '
                     '/YYYY/N/ path shape'),
        },
        'paper_page': {
            'url': f'{KR_BASE}/2020/1/',
            'role': ('paper page; citation_title, repeated citation_author, '
                     'citation_publication_date, citation_doi, KR venue meta '
                     'and the original Abstract section'),
        },
        'robots': {
            'url': f'{KR_BASE}/robots.txt',
            'role': ('observed to contain only the sitemap URL; no Disallow '
                     'observed; not fetched by this tool'),
        },
        'sitemap': {
            'url': f'{KR_BASE}/sitemap.xml',
            'role': 'listed by robots; available for discovery but not fetched',
        },
    },
    'access': {
        'anonymous_allowed': True,
        'api_key_required': False,
        'self_limited_requests_per_second': 1.0,
        'pdf_or_fulltext_download': False,
        'redirects_followed': False,
    },
    'licensing': {
        'publisher': ('International Joint Conferences on Artificial '
                      'Intelligence Organization (IJCAI Organization)'),
        'observed_publisher_statement': (
            'Copyright © 2020 International Joint Conferences on Artificial '
            'Intelligence Organization'),
        'license_status': 'uncertain-not-cc0',
        'open_license_claimed': False,
        'license_basis': 'observed publisher page copyright notice',
        'abstract_rights': (
            'The original published abstract is quoted for label-free research '
            'metadata only.  No CC0 or other open license is asserted for the '
            'abstract text; redistribution rights remain unresolved.'),
    },
}

KR_LICENSE = SOURCE_DOCUMENTATION['licensing']

_INDEX_PATH = re.compile(r'^/(\d{4})/?$')
_PAGE_PATH = re.compile(r'^/(\d{4})/(\d+)/?$')
_YEAR_PREFIX = re.compile(r'^\s*(\d{4})(?:[-/]|$)')
_SPACE = re.compile(r'\s+')
_COPYRIGHT = re.compile(r'\bcopyright\b', re.IGNORECASE)


class KrError(ValueError):
    """Invalid audit/corpus input, publisher page or impossible request plan."""


class _Element:
    __slots__ = ('tag', 'attrs', 'children', 'data', 'parent')

    def __init__(self, tag: str | None = None, attrs: dict | None = None,
                 data: str | None = None):
        self.tag = tag
        self.attrs = attrs or {}
        self.children: list['_Element'] = []
        self.data = data
        self.parent: '_Element | None' = None


_VOID_TAGS = frozenset({
    'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link',
    'meta', 'param', 'source', 'track', 'wbr',
})
_RAW_SKIP = frozenset({
    'script', 'style', 'noscript', 'template', 'svg', 'iframe', 'object',
    'canvas', 'annotation', 'annotation-xml',
})
_BLOCK_TAGS = frozenset({
    'address', 'article', 'aside', 'blockquote', 'br', 'dd', 'div', 'dl',
    'dt', 'figcaption', 'figure', 'footer', 'form', 'h1', 'h2', 'h3', 'h4',
    'h5', 'h6', 'header', 'hr', 'li', 'main', 'nav', 'ol', 'p', 'pre',
    'section', 'table', 'tbody', 'td', 'tfoot', 'th', 'thead', 'tr', 'ul',
})
_BOUNDARY_TAGS = frozenset({'footer', 'nav'})
_BOUNDARY_HEADINGS = frozenset({
    'keywords', 'references', 'acknowledgments', 'acknowledgements',
})
_HEADING_LEVELS = {
    'h1': 1, 'h2': 2, 'h3': 3, 'h4': 4, 'h5': 5, 'h6': 6,
}


class _TreeParser(HTMLParser):
    """Small forgiving DOM builder; raw/script/style content is never text."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _Element('document')
        self.stack = [self.root]

    def _append(self, node: _Element) -> None:
        parent = self.stack[-1]
        node.parent = parent
        parent.children.append(node)

    def handle_starttag(self, tag, attrs):
        node = _Element(tag, dict(attrs))
        self._append(node)
        if tag not in _VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self._append(_Element(tag, dict(attrs)))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return

    def handle_data(self, data):
        if data:
            self._append(_Element(data=data))

    def handle_comment(self, data):
        return

    def handle_decl(self, decl):
        return

    def handle_pi(self, data):
        return

    def unknown_decl(self, data):
        return


def _walk(node: _Element):
    yield node
    for child in node.children:
        yield from _walk(child)


def _text_of(node: _Element) -> str:
    parts: list[str] = []

    def walk(current: _Element) -> None:
        if current.tag is None:
            parts.append(current.data or '')
            return
        if current.tag in _RAW_SKIP:
            return
        if current.tag == 'br':
            parts.append(' ')
            return
        block = current.tag in _BLOCK_TAGS
        if block:
            parts.append(' ')
        for child in current.children:
            walk(child)
        if block:
            parts.append(' ')

    walk(node)
    return _SPACE.sub(' ', ''.join(parts)).strip()


def _meaningful(nodes: list[_Element]) -> bool:
    for node in nodes:
        if node.tag is not None:
            return True
        if node.data and node.data.strip():
            return True
    return False


def _with_children_after(node: _Element) -> list[_Element]:
    current = node
    while current.parent is not None:
        parent = current.parent
        index = next(
            (position for position, child in enumerate(parent.children)
             if child is current), None)
        if index is None:
            return []
        following = parent.children[index + 1:]
        if _meaningful(following):
            return following
        current = parent
    return []


def _collect_section(nodes: list[_Element], parts: list[str]) -> bool:
    """Collect section text until the next h1/h2/footer/nav boundary."""
    for node in nodes:
        if node.tag is None:
            parts.append(node.data or '')
            continue
        if node.tag in _RAW_SKIP:
            continue
        if node.tag in _HEADING_LEVELS:
            if _HEADING_LEVELS[node.tag] <= 2:
                return True
            label = _text_of(node).casefold().strip().rstrip(':#¶§.').strip()
            if label in _BOUNDARY_HEADINGS:
                return True
        if node.tag in _BOUNDARY_TAGS:
            return True
        block = node.tag in _BLOCK_TAGS
        if block:
            parts.append(' ')
        if _collect_section(node.children, parts):
            return True
        if block:
            parts.append(' ')
    return False


def _abstract_section(document: _Element) -> tuple[str | None, str | None]:
    heading = None
    for node in _walk(document):
        if _in_skipped_subtree(node):
            continue
        if node.tag not in _HEADING_LEVELS:
            continue
        if _HEADING_LEVELS[node.tag] > 2:
            continue
        label = _text_of(node).casefold().strip().rstrip(':#¶§.').strip()
        if label == 'abstract':
            heading = node
            break
    if heading is None:
        return None, 'abstract-section-missing'
    roots = _with_children_after(heading)
    if not roots:
        return None, 'abstract-section-empty'
    parts: list[str] = []
    _collect_section(roots, parts)
    text = _SPACE.sub(' ', ''.join(parts)).strip()
    if not text:
        return None, 'abstract-section-empty'
    return text, None


def _meta_values(document: _Element) -> dict[str, list[str]]:
    values: dict[str, list[str]] = defaultdict(list)
    for node in _walk(document):
        if node.tag != 'meta':
            continue
        if _in_skipped_subtree(node):
            continue
        key = (node.attrs.get('name') or node.attrs.get('property') or '')
        key = key.strip().lower()
        value = node.attrs.get('content')
        if key and isinstance(value, str) and value.strip():
            values[key].append(value.strip())
    return values


def _first_meta(meta: dict[str, list[str]], key: str) -> str | None:
    for value in meta.get(key, ()):
        if value:
            return value
    return None


def _canonical_link(document: _Element) -> str | None:
    for node in _walk(document):
        if node.tag != 'link':
            continue
        if _in_skipped_subtree(node):
            continue
        rel = (node.attrs.get('rel') or '').lower().split()
        href = node.attrs.get('href')
        if 'canonical' in rel and isinstance(href, str) and href.strip():
            return href.strip()
    return None


def _first_tag_text(document: _Element, tag: str) -> str | None:
    for node in _walk(document):
        if node.tag == tag:
            if _in_skipped_subtree(node):
                continue
            text = _text_of(node)
            if text:
                return text
    return None


def _in_skipped_subtree(node: _Element) -> bool:
    current = node.parent
    while current is not None:
        if current.tag in _RAW_SKIP:
            return True
        current = current.parent
    return False


def _copyright_text(document: _Element) -> str | None:
    for node in _walk(document):
        if node.tag is not None or not node.data:
            continue
        if _in_skipped_subtree(node):
            continue
        if not _COPYRIGHT.search(node.data):
            continue
        text = _SPACE.sub(' ', node.data).strip()
        if 4 <= len(text) <= 300:
            return text
    return None


def _safe_title(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return normalize_title(value)
    except (ValueError, TypeError):
        return None


def _parse_year(value: object) -> int | None:
    if not isinstance(value, str):
        return None
    match = _YEAR_PREFIX.match(value)
    if not match:
        return None
    year = int(match.group(1))
    if 1900 <= year <= 2100:
        return year
    return None


def _normalized_year(url: str) -> int | None:
    parsed, _ = normalize_page_url(url)
    if parsed is None:
        return None
    return int(parsed.split('/')[3])


def index_url(year: int) -> str:
    if isinstance(year, bool) or not isinstance(year, int):
        raise KrError('index year must be an integer')
    if not 1900 <= year <= 2100:
        raise KrError(f'index year out of range: {year}')
    return f'{KR_BASE}/{year}/'


def _normalize_url(value: object, pattern: re.Pattern[str],
                   label: str) -> tuple[str | None, str | None]:
    if not isinstance(value, str) or not value.strip():
        return None, f'{label}:empty-url'
    candidate = value.strip()
    if not candidate.startswith(('http://', 'https://')):
        candidate = urljoin(f'{KR_BASE}/', candidate)
    parts = urlsplit(candidate)
    if parts.scheme != 'https':
        return None, f'{label}:non-https'
    if parts.hostname != KR_HOST:
        return None, f'{label}:cross-host'
    if parts.port not in (None, 443):
        return None, f'{label}:nonstandard-port'
    if parts.query or parts.fragment:
        return None, f'{label}:query-or-fragment'
    match = pattern.fullmatch(parts.path)
    if match is None:
        return None, f'{label}:not-{label}-path'
    if label == 'index':
        return f'{KR_BASE}/{match.group(1)}/', None
    return f'{KR_BASE}/{match.group(1)}/{match.group(2)}/', None


def normalize_index_url(value: object) -> tuple[str | None, str | None]:
    return _normalize_url(value, _INDEX_PATH, 'index')


def normalize_page_url(value: object) -> tuple[str | None, str | None]:
    return _normalize_url(value, _PAGE_PATH, 'page')


def _assert_request_url(url: str, kind: str) -> None:
    if kind == 'kr-index':
        normalized, reason = normalize_index_url(url)
    elif kind == 'kr-paper':
        normalized, reason = normalize_page_url(url)
    else:
        raise KrError(f'unknown request kind {kind!r}')
    if reason is not None:
        raise KrError(f'refusing {kind} URL {url!r}: {reason}')
    if normalized != url:
        raise KrError(f'{kind} URL is not canonical: {url!r} -> {normalized!r}')


def _index_link_url(href: object, year: int) -> tuple[str | None, str | None]:
    if isinstance(href, str):
        candidate = href.strip()
        if candidate and not candidate.startswith(('http://', 'https://', '/')):
            candidate = urljoin(f'{KR_BASE}/{year}/', candidate)
        return normalize_page_url(candidate)
    return normalize_page_url(href)


def discover_index(html_text: str, year: int) -> dict:
    """Return unique paper links and duplicate-title groups for one year."""
    if not isinstance(html_text, str) or not html_text:
        return {'year': year, 'url': index_url(year), 'links': [],
                'by_title': {}, 'ambiguous_titles': {}, 'ignored': [],
                'ignored_count': 0}
    document = _TreeParser()
    document.feed(html_text)
    document.close()
    links: list[dict] = []
    by_title: dict[str, list[str]] = defaultdict(list)
    ignored: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for node in _walk(document.root):
        if node.tag != 'a':
            continue
        if _in_skipped_subtree(node):
            continue
        href = node.attrs.get('href')
        url, reason = _index_link_url(href, year)
        if reason is not None:
            if href:
                ignored.append({'href': str(href)[:300], 'reason': reason})
            continue
        link_year = _normalized_year(url)
        if link_year != year:
            ignored.append({'href': str(href)[:300],
                            'reason': 'different-year'})
            continue
        title = _text_of(node)
        normalized = _safe_title(title)
        if normalized is None:
            ignored.append({'href': str(href)[:300], 'reason': 'empty-title'})
            continue
        key = (normalized, url)
        if key in seen:
            continue
        seen.add(key)
        links.append({'url': url, 'title': title,
                      'normalized_title': normalized})
        by_title[normalized].append(url)
    ambiguous = {title: urls for title, urls in by_title.items()
                 if len(urls) > 1}
    return {
        'year': year,
        'url': index_url(year),
        'links': links,
        'by_title': {title: list(urls) for title, urls in by_title.items()},
        'ambiguous_titles': ambiguous,
        'ignored': ignored[:50],
        'ignored_count': len(ignored),
    }


def select_index_link(discovery: dict, paper: dict) -> tuple[str | None, str | None]:
    normalized = _safe_title(paper.get('title'))
    if normalized is None:
        return None, 'missing-title'
    urls = (discovery.get('by_title') or {}).get(normalized) or []
    if not urls:
        return None, 'no-index-match'
    if len(urls) > 1:
        return None, f'ambiguous-index-title:{len(urls)}'
    return urls[0], None


def extract_page(html_text: str, request_url: str) -> dict:
    """Extract publisher metadata and the original Abstract section."""
    request, request_reason = normalize_page_url(request_url)
    if request_reason is not None:
        raise KrError(f'invalid paper page URL {request_url!r}: {request_reason}')
    if not isinstance(html_text, str) or not html_text:
        return {
            'request_url': request,
            'canonical_url': None,
            'canonical_reason': 'empty-html',
            'title': None,
            'authors': [],
            'year': None,
            'doi': None,
            'doi_input': None,
            'venue_names': [],
            'dates': {},
            'abstract_text': None,
            'abstract_reason': 'abstract-section-missing',
            'copyright': None,
            'meta_description_present': False,
        }
    parser = _TreeParser()
    parser.feed(html_text)
    parser.close()
    document = parser.root
    meta = _meta_values(document)

    canonical_value = _canonical_link(document)
    if canonical_value is None:
        canonical, canonical_reason = request, None
    else:
        canonical_candidate = canonical_value
        if not canonical_candidate.startswith(('http://', 'https://', '/')):
            canonical_candidate = urljoin(request, canonical_candidate)
        canonical, canonical_reason = normalize_page_url(canonical_candidate)

    title = _first_meta(meta, 'citation_title')
    if title is None:
        title = _first_tag_text(document, 'h1')

    authors = [value for value in meta.get('citation_author', ())
               if value.strip()]

    publication_date = _first_meta(meta, 'citation_publication_date')
    date = _first_meta(meta, 'citation_date')
    online_date = _first_meta(meta, 'citation_online_date')
    year = None
    for value in (publication_date, date, online_date,
                  _first_meta(meta, 'citation_year')):
        year = _parse_year(value)
        if year is not None:
            break

    doi_input = _first_meta(meta, 'citation_doi')
    doi = normalize_doi(doi_input or '')

    venue_names: list[str] = []
    for key in ('citation_journal_abbrev', 'citation_journal_title',
                'citation_conference_title'):
        for value in meta.get(key, ()):
            cleaned = _SPACE.sub(' ', value).strip()
            if cleaned and cleaned not in venue_names:
                venue_names.append(cleaned)

    abstract_text, abstract_reason = _abstract_section(document)
    return {
        'request_url': request,
        'canonical_url': canonical,
        'canonical_reason': canonical_reason,
        'title': title,
        'authors': authors,
        'year': year,
        'doi': doi['normalized'] if doi['valid'] else None,
        'doi_input': doi_input,
        'doi_invalid_reason': doi['reason'] if not doi['valid'] else None,
        'venue_names': venue_names,
        'dates': {
            'publication_date': publication_date,
            'date': date,
            'online_date': online_date,
        },
        'abstract_text': abstract_text,
        'abstract_reason': abstract_reason,
        'copyright': _copyright_text(document),
        'meta_description_present': bool(meta.get('description')),
    }


def candidate_from_page(page: dict) -> dict:
    title = page.get('title')
    normalized = _safe_title(title)
    return {
        'work_id': page.get('canonical_url'),
        'doi': page.get('doi'),
        'doi_input': page.get('doi_input'),
        'title': title,
        'normalized_title': normalized,
        'year': page.get('year'),
        'authors': list(page.get('authors') or ()),
        'source_names': list(page.get('venue_names') or ()),
        'type': 'proceedings-article',
        'record_dates': dict(page.get('dates') or {}),
        'abstract_inverted_index': None,
    }


def _identity_failure(decision: dict) -> str:
    reason = decision.get('failure_reason')
    candidates = decision.get('candidates') or []
    if candidates:
        specific = (candidates[0].get('evidence') or {}).get('reason')
        if specific:
            reason = specific
    return str(reason or decision.get('match_status') or 'not-confirmed')


def _strict_identity_rejection(paper: dict, candidate: dict) -> str | None:
    doi = normalize_doi(paper.get('doi', ''))
    candidate_doi = candidate.get('doi')
    if (doi['valid'] and candidate_doi is not None
            and candidate_doi != doi['normalized']):
        return 'doi-conflict'
    return None


def evaluate_page(paper: dict, page: dict, config: dict,
                  expected_url: str | None = None) -> dict:
    """Evaluate one publisher page against the established match/content gates.

    Returns one of ``accepted-candidate``, ``matched-no-usable-abstract`` or
    ``identity-rejected``.  Nothing is accepted from the page description or
    from a non-Abstract section.
    """
    if page.get('canonical_reason'):
        return {
            'status': 'identity-rejected',
            'reason': f'canonical-url:{page["canonical_reason"]}',
            'decision': None,
            'candidate': None,
            'abstract': None,
        }
    canonical = page.get('canonical_url')
    if canonical is None:
        return {
            'status': 'identity-rejected',
            'reason': 'canonical-url:missing',
            'decision': None,
            'candidate': None,
            'abstract': None,
        }
    if expected_url is not None:
        expected, reason = normalize_page_url(expected_url)
        if reason is not None or expected != canonical:
            return {
                'status': 'identity-rejected',
                'reason': f'canonical-url-mismatch:{reason or canonical}',
                'decision': None,
                'candidate': None,
                'abstract': None,
            }
    if not page.get('title'):
        return {
            'status': 'identity-rejected',
            'reason': 'missing-source-title',
            'decision': None,
            'candidate': None,
            'abstract': None,
        }
    if not isinstance(page.get('year'), int):
        return {
            'status': 'identity-rejected',
            'reason': 'missing-source-year',
            'decision': None,
            'candidate': None,
            'abstract': None,
        }
    candidate = candidate_from_page(page)
    candidate['routes'] = ['kr-paper']
    try:
        decision = evaluate_candidates(
            paper, [candidate],
            [{'route': 'kr-paper', 'truncated': False}], config)
    except (ValueError, TypeError) as exc:
        return {
            'status': 'identity-rejected',
            'reason': f'invalid-identity-input:{type(exc).__name__}',
            'decision': None,
            'candidate': candidate,
            'abstract': None,
        }
    result = {
        'status': 'identity-rejected',
        'reason': _identity_failure(decision),
        'decision': decision,
        'candidate': candidate,
        'abstract': None,
    }
    if decision.get('match_status') != 'confirmed':
        return result
    rejection = _strict_identity_rejection(paper, candidate)
    if rejection is not None:
        result['reason'] = rejection
        return result
    text = page.get('abstract_text')
    if not isinstance(text, str) or not text.strip():
        result['status'] = 'matched-no-usable-abstract'
        result['reason'] = (page.get('abstract_reason')
                            or 'source-abstract-missing')
        return result
    try:
        screen = screen_content(paper.get('title', ''), text, config)
    except ValueError as exc:
        result['status'] = 'matched-no-usable-abstract'
        result['reason'] = f'abstract-screen-error:{type(exc).__name__}'
        return result
    if screen.get('content_status') != 'usable':
        result['status'] = 'matched-no-usable-abstract'
        result['reason'] = (f'abstract-screen:{screen.get("content_status")}:'
                            f'{screen.get("reason")}')
        return result
    result['status'] = 'accepted-candidate'
    result['reason'] = None
    result['abstract'] = {
        'text': text,
        'sha256': exact_fingerprint(text),
        'whitespace_sha256': whitespace_fingerprint(text),
        'token_count': token_count(text),
        'content_status': 'usable',
        'quality_screens': screen,
        'reconstruction': {
            'reconstructor': KR_RECONSTRUCTOR,
            'status': 'extracted',
            'source_section': 'Abstract',
            'whitespace_normalization': 'collapse-html-whitespace-v1',
        },
        'source_field': 'abstract-section',
    }
    return result


def _title_sha256(paper: dict) -> str:
    title = paper.get('title')
    text = ' '.join(title.split()) if isinstance(title, str) else ''
    return acquisition.sha256_text(text)


def _license_for(page: dict) -> dict:
    license_record = dict(KR_LICENSE)
    license_record.pop('observed_publisher_statement', None)
    if page.get('copyright'):
        license_record['observed_publisher_statement'] = page['copyright']
    else:
        license_record['observed_publisher_statement'] = None
        license_record['statement_note'] = (
            'No explicit copyright sentence was extracted from this page; '
            'rights remain uncertain.')
    license_record['source_page'] = page.get('request_url')
    return license_record


def _accepted_path(out_dir: Path, paper_id: object) -> Path:
    text = str(paper_id)
    if not re.fullmatch(r'[A-Za-z0-9._-]+', text):
        raise KrError(f'paper id {paper_id!r} is unsafe for an accepted filename')
    return Path(out_dir) / 'accepted' / f'{text}.json'


def build_accepted_record(out_dir: Path, paper: dict, evaluation: dict,
                          page: dict, unit: dict) -> dict:
    """Build a schema-1 accepted record with genuine publisher provenance."""
    candidate = evaluation['candidate']
    abstract = evaluation['abstract']
    decision = evaluation['decision']
    lookup = _lookup_for_paper(unit, paper['id'], 'kr-paper') or {}
    record = {
        'schema_version': acquisition.ACCEPTED_SCHEMA,
        'kind': 'label-free recovered abstract',
        'paper': _paper_six_fields(paper),
        'source': {
            'source_id': SOURCE_ID,
            'provider_id': SOURCE_ID,
            'provider': SOURCE_DOCUMENTATION['provider'],
            'request_id': unit['request_id'],
            'response_file': f'responses/{unit["request_id"]}.json',
            'response_checksum': unit['checksum'],
            'response_body_sha256': unit.get('body_sha256'),
            'response_source_body_sha256': unit.get('source_body_sha256'),
            'url': unit.get('url'),
            'canonical_url': page.get('canonical_url'),
            'http_status': unit.get('status'),
            'retrieved_at': unit.get('retrieved_at'),
            'access_mode': 'anonymous',
            'lookup_kind': 'kr-paper',
            'lookup_value': lookup.get('lookup'),
            'query_meta': unit.get('query_meta'),
            'discovery': {
                'kind': 'kr-index',
                'request_id': (unit.get('query_meta') or {}).get(
                    'index_request_id'),
                'response_checksum': (unit.get('query_meta') or {}).get(
                    'index_response_checksum'),
                'index_year': (unit.get('query_meta') or {}).get(
                    'index_year'),
            },
        },
        'identity': {
            'match_status': 'confirmed',
            'confidence_class': decision.get('confidence_class'),
            'evidence': decision.get('evidence'),
            'strict_rules': [
                'normalized-title-and-year-per-abstract-match-v1',
                'publisher-canonical-url-is-work-id',
                'doi-conflict-rejected',
                'html-abstract-section-only',
                'no-meta-description-or-generated-summary',
                'no-cross-host-redirect-or-fulltext-download',
            ],
            'candidate': {
                'work_id': candidate.get('work_id'),
                'title': candidate.get('title'),
                'year': candidate.get('year'),
                'doi': candidate.get('doi'),
                'doi_input': candidate.get('doi_input'),
                'doi_invalid_reason': page.get('doi_invalid_reason'),
                'authors': candidate.get('authors'),
                'source_names': candidate.get('source_names'),
                'type': candidate.get('type'),
                'external_ids': ({'doi': candidate['doi']}
                                 if candidate.get('doi') else {}),
                'corpus_id': None,
                'url': candidate.get('work_id'),
            },
            'deduplicated_sources': [],
        },
        'abstract': abstract,
        'license': _license_for(page),
        'recovered_utc': acquisition.now_utc(),
    }
    if 'dataset' in paper:
        record['paper']['dataset'] = paper['dataset']
    acquisition._assert_no_label_fields(record, 'accepted-record')
    if not record['identity']['candidate']['work_id']:
        raise KrError('accepted record requires a publisher work id')
    return record


def _paper_six_fields(paper: dict) -> dict:
    return acquisition.six_fields(paper)


def _lookup_for_paper(unit: dict, paper_id: object,
                      kind: str) -> dict | None:
    for lookup in unit.get('lookups') or ():
        if (isinstance(lookup, dict)
                and lookup.get('paper_id') == paper_id
                and lookup.get('kind') == kind):
            return lookup
    return None


def _unit_stop(unit: dict) -> str | None:
    if unit.get('stop_reason'):
        return str(unit['stop_reason'])
    status = unit.get('status')
    if status in acquisition.STOP_STATUSES:
        return acquisition.STOP_STATUSES[status]
    if unit.get('transport_error'):
        return 'transport-failure'
    if status in (301, 302, 303, 307, 308):
        return 'redirect-not-followed'
    if isinstance(status, int) and 500 <= status < 600:
        return f'http-{status}-server'
    return None


def _request_id(spec: acquisition.RequestSpec) -> str:
    return fingerprint({
        'version': KR_VERSION,
        'source': spec.source,
        'kind': spec.kind,
        'method': spec.method,
        'url': spec.url,
        'query_meta': spec.query_meta,
    })


def build_index_spec(year: int) -> acquisition.RequestSpec:
    url = index_url(year)
    _assert_request_url(url, 'kr-index')
    return acquisition.RequestSpec(
        source=SOURCE_ID,
        kind='kr-index',
        method='GET',
        url=url,
        body=None,
        fields=(),
        lookups=({'paper_id': f'kr-index:{year}', 'kind': 'kr-index',
                  'lookup': url},),
        query_meta={'year': year},
    )


def build_page_spec(paper: dict, url: str,
                    index_unit: dict | None = None) -> acquisition.RequestSpec:
    _assert_request_url(url, 'kr-paper')
    year = _normalized_year(url)
    if not isinstance(paper.get('year'), int) or paper['year'] != year:
        raise KrError(
            f'paper {paper["id"]} year {paper.get("year")!r} does not match '
            f'page URL year {year!r}')
    query_meta = {
        'paper_id': paper['id'],
        'title_sha256': _title_sha256(paper),
        'year': paper['year'],
        'canonical_url': url,
        'index_year': year,
    }
    if index_unit is not None:
        query_meta['index_request_id'] = index_unit.get('request_id')
        query_meta['index_response_checksum'] = index_unit.get('checksum')
    return acquisition.RequestSpec(
        source=SOURCE_ID,
        kind='kr-paper',
        method='GET',
        url=url,
        body=None,
        fields=(),
        lookups=({'paper_id': paper['id'], 'kind': 'kr-paper',
                  'lookup': url},),
        query_meta=query_meta,
    )


def _stored_headers(headers: dict) -> dict:
    keep = ('content-type', 'content-length', 'location', 'date', 'server',
            'cache-control', 'etag', 'last-modified', 'retry-after',
            'x-ratelimit-limit', 'x-ratelimit-remaining',
            'x-ratelimit-reset')
    return {key.lower(): str(value) for key, value in headers.items()
            if key.lower() in keep}


def _execute_spec(spec: acquisition.RequestSpec, budget: acquisition.Budget,
                  transport, out_dir: Path, timeout: float) -> dict | None:
    _assert_request_url(spec.url, spec.kind)
    request_id = _request_id(spec)
    path = out_dir / 'responses' / f'{request_id}.json'
    if path.exists():
        try:
            unit = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise KrError(f'cannot read cached response unit {path}: {exc}') from exc
        if not isinstance(unit, dict):
            raise KrError(f'cached response unit {path} is not an object')
        if unit.get('checksum') != acquisition.unit_checksum(unit):
            raise KrError(f'cached response unit checksum mismatch: {path}')
        return unit
    if not budget.can_start():
        return None
    try:
        budget.wait()
    except acquisition.AcquisitionError:
        return None
    headers = {
        'Accept': 'text/html,application/xhtml+xml;q=0.9,*/*;q=0.1',
        'User-Agent': 'reading-priority-kr-metadata/1 (label-free; anonymous)',
    }
    budget.consume()
    started = acquisition.now_utc()
    response = None
    transport_error = None
    try:
        response = transport.request(spec.method, spec.url, None, headers,
                                     timeout)
    except acquisition.TransportError as exc:
        transport_error = str(exc)
    except Exception as exc:  # bounded, credential-free transport failures
        transport_error = f'transport failure: {type(exc).__name__}: {exc}'

    if response is None:
        unit = {
            'schema_version': acquisition.UNIT_SCHEMA,
            'kind': 'metadata-acquisition-response-unit',
            'request_id': request_id,
            'source': spec.source,
            'source_kind': spec.kind,
            'method': spec.method,
            'url': spec.url,
            'request_body': None,
            'request_fields': [],
            'lookups': list(spec.lookups),
            'query_meta': spec.query_meta,
            'access_mode': 'anonymous',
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
            'elapsed_seconds': None,
            'stop_reason': 'transport-failure',
        }
    else:
        raw = response.body
        source_sha = acquisition.sha256_bytes(raw)
        body_text = None
        body_base64 = None
        parse_error = None
        try:
            body_text = raw.decode('utf-8')
            body_sha = source_sha
        except UnicodeDecodeError:
            body_base64 = base64.b64encode(raw).decode('ascii')
            body_sha = source_sha
            parse_error = 'body-not-utf8'
        status = response.status
        stop_reason = _status_stop(status)
        unit = {
            'schema_version': acquisition.UNIT_SCHEMA,
            'kind': 'metadata-acquisition-response-unit',
            'request_id': request_id,
            'source': spec.source,
            'source_kind': spec.kind,
            'method': spec.method,
            'url': spec.url,
            'request_body': None,
            'request_fields': [],
            'lookups': list(spec.lookups),
            'query_meta': spec.query_meta,
            'access_mode': 'anonymous',
            'status': status,
            'response_headers': _stored_headers(response.headers),
            'body_sha256': body_sha,
            'source_body_sha256': source_sha,
            'redacted': False,
            'body': None,
            'body_text': body_text,
            'body_base64': body_base64,
            'parse_error': parse_error,
            'transport_error': None,
            'retrieved_at': acquisition.now_utc(),
            'elapsed_seconds': response.elapsed_seconds,
            'stop_reason': stop_reason,
        }
    unit['checksum'] = acquisition.unit_checksum(unit)
    acquisition._write_exclusive_json(path, unit)
    unit['_fresh'] = True
    return unit


def _status_stop(status: object) -> str | None:
    if status in acquisition.STOP_STATUSES:
        return acquisition.STOP_STATUSES[status]
    if status in (301, 302, 303, 307, 308):
        return 'redirect-not-followed'
    if isinstance(status, int) and 500 <= status < 600:
        return f'http-{status}-server'
    return None


def page_unit_reuse_reason(unit: dict, paper: dict) -> str | None:
    """Explain why a cached page unit does not describe the current paper row."""
    if unit.get('source') != SOURCE_ID:
        return 'foreign-source'
    if unit.get('source_kind') != 'kr-paper':
        return 'wrong-kind'
    if _lookup_for_paper(unit, paper.get('id'), 'kr-paper') is None:
        return 'not-for-paper'
    meta = unit.get('query_meta') or {}
    if meta.get('paper_id') != paper.get('id'):
        return 'paper-id-mismatch'
    if meta.get('title_sha256') != _title_sha256(paper):
        return 'stale-title'
    if not isinstance(meta.get('year'), int) or meta.get('year') != paper.get('year'):
        return 'stale-year'
    request_url, reason = normalize_page_url(unit.get('url'))
    if reason is not None:
        return f'invalid-unit-url:{reason}'
    lookup = _lookup_for_paper(unit, paper.get('id'), 'kr-paper') or {}
    lookup_url, lookup_reason = normalize_page_url(lookup.get('lookup'))
    if lookup_reason is not None or lookup_url != request_url:
        return 'lookup-url-mismatch'
    canonical = meta.get('canonical_url')
    if canonical is not None:
        canonical_url, canonical_reason = normalize_page_url(canonical)
        if canonical_reason is not None or canonical_url != request_url:
            return 'query-meta-url-mismatch'
    return None


def index_unit_reuse_reason(unit: dict, year: int) -> str | None:
    if unit.get('source') != SOURCE_ID:
        return 'foreign-source'
    if unit.get('source_kind') != 'kr-index':
        return 'wrong-kind'
    meta = unit.get('query_meta') or {}
    if meta.get('year') != year:
        return 'stale-year'
    url, reason = normalize_index_url(unit.get('url'))
    if reason is not None:
        return f'invalid-unit-url:{reason}'
    if url != index_url(year):
        return 'index-url-mismatch'
    lookup = (unit.get('lookups') or [{}])[0]
    if not isinstance(lookup, dict) or lookup.get('kind') != 'kr-index':
        return 'lookup-kind-mismatch'
    return None


def load_corpus_covered(path: Path | str) -> dict:
    """Read a metadata corpus only to skip already-covered paper IDs."""
    source = Path(path)
    try:
        raw = source.read_bytes()
    except OSError as exc:
        raise KrError(f'cannot read metadata corpus {source}: {exc}') from exc
    try:
        document = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KrError(f'invalid metadata corpus JSON {source}: {exc}') from exc
    acquisition._assert_no_label_fields(document, 'corpus')
    if not isinstance(document, dict):
        raise KrError('metadata corpus must be a JSON object')
    papers = document.get('papers')
    if not isinstance(papers, list):
        raise KrError('metadata corpus must contain a papers list')
    covered: set[str] = set()
    for index, row in enumerate(papers):
        if not isinstance(row, dict):
            raise KrError(f'corpus papers[{index}] must be an object')
        paper_id = row.get('id')
        if not isinstance(paper_id, str) or not paper_id:
            raise KrError(f'corpus papers[{index}].id must be a nonempty string')
        text = row.get('abstract')
        if isinstance(text, str) and text.strip():
            covered.add(paper_id)
    return {
        'path': str(source),
        'sha256': acquisition.sha256_bytes(raw),
        'size_bytes': len(raw),
        'papers': len(papers),
        'covered_ids': covered,
        'covered_count': len(covered),
    }


def _state_reason(state: dict) -> str | None:
    if state.get('final_status') in ('accepted', 'already_accepted',
                                     'would_accept'):
        return None
    if state.get('final_reason'):
        return state['final_reason']
    evaluation = state.get('evaluation') or {}
    status = evaluation.get('status')
    if status == 'matched-no-usable-abstract':
        return evaluation.get('reason') or 'source-abstract-missing'
    if status == 'identity-rejected':
        return 'identity-rejected:' + str(evaluation.get('reason'))
    if status == 'accepted-candidate' and not state.get('final_status'):
        return 'not-written'
    if state.get('attempts'):
        if state.get('source_errors'):
            return 'source-error:' + str(state['source_errors'][-1])
        return 'no-usable-source-result'
    if state.get('not_attempted_reason'):
        return state['not_attempted_reason']
    return 'not-attempted'


def _coverage_counts(records: dict) -> dict:
    by_dataset = Counter()
    by_venue = Counter()
    by_year = Counter()
    by_source = Counter()
    for record in records.values():
        paper = record.get('paper', {})
        by_dataset[str(paper.get('dataset', 'unknown'))] += 1
        by_venue[str(paper.get('venue', ''))] += 1
        by_year[str(paper.get('year'))] += 1
        by_source[str((record.get('source') or {}).get('source_id'))] += 1
    return {
        'accepted_by_dataset': dict(sorted(by_dataset.items())),
        'accepted_by_venue': dict(sorted(by_venue.items())),
        'accepted_by_year': dict(sorted(by_year.items())),
        'accepted_by_source': dict(sorted(by_source.items())),
    }


def _apply_page_unit(unit: dict, paper: dict, state: dict, config: dict,
                     out_dir: Path, collisions, commit: bool,
                     reused: bool) -> str | None:
    """Apply one page unit; return a stop reason when the unit stopped."""
    request_id = unit.get('request_id')
    attempt = {
        'source_id': SOURCE_ID,
        'kind': 'kr-paper',
        'url': unit.get('url'),
        'request_id': request_id,
        'response_file': f'responses/{request_id}.json',
        'http_status': unit.get('status'),
        'reused': reused,
        'outcome': None,
    }
    state['attempts'].append(attempt)
    stop = _unit_stop(unit)
    if stop is not None:
        attempt['outcome'] = stop
        state['source_errors'].append(stop)
        return stop
    if unit.get('status') != 200:
        attempt['outcome'] = f'http-{unit.get("status")}'
        state['final_status'] = 'rejected'
        state['final_reason'] = f'source-error:http-{unit.get("status")}'
        return None
    if unit.get('transport_error'):
        attempt['outcome'] = 'transport-failure'
        state['final_status'] = 'rejected'
        state['final_reason'] = 'source-error:transport-failure'
        return None
    if unit.get('parse_error'):
        attempt['outcome'] = str(unit['parse_error'])
        state['final_status'] = 'rejected'
        state['final_reason'] = f'source-error:{unit["parse_error"]}'
        return None
    body_text = unit.get('body_text')
    if not isinstance(body_text, str):
        attempt['outcome'] = 'body-missing'
        state['final_status'] = 'rejected'
        state['final_reason'] = 'source-error:body-missing'
        return None
    lookup = _lookup_for_paper(unit, paper['id'], 'kr-paper') or {}
    try:
        page = extract_page(body_text, unit.get('url'))
    except (KrError, RecursionError) as exc:
        attempt['outcome'] = f'page-parse-error:{type(exc).__name__}:{exc}'
        state['final_status'] = 'rejected'
        state['final_reason'] = f'source-error:page-parse:{type(exc).__name__}'
        return None
    evaluation = evaluate_page(paper, page, config,
                               expected_url=lookup.get('lookup'))
    state['evaluation'] = evaluation
    attempt['evaluation_status'] = evaluation.get('status')
    attempt['evaluation_reason'] = evaluation.get('reason')
    attempt['confidence_class'] = (
        (evaluation.get('decision') or {}).get('confidence_class'))
    if evaluation.get('status') != 'accepted-candidate':
        attempt['outcome'] = evaluation.get('status')
        state['final_status'] = 'rejected'
        state['final_reason'] = _state_reason(
            {**state, 'final_status': 'rejected', 'final_reason': None,
             'evaluation': evaluation, 'attempts': []})
        return None
    record = build_accepted_record(out_dir, paper, evaluation, page, unit)
    collision = collisions.check(record)
    if collision is not None:
        attempt['outcome'] = collision['reason']
        state['final_status'] = 'rejected'
        state['final_reason'] = collision['reason']
        state['related_ids'] = collision['related_ids']
        return None
    path = _accepted_path(out_dir, paper['id'])
    if path.exists():
        attempt['outcome'] = 'already-accepted'
        state['final_status'] = 'already_accepted'
        state['final_reason'] = None
        return None
    if not commit:
        attempt['outcome'] = 'would-accept'
        state['final_status'] = 'would_accept'
        state['final_reason'] = None
        return None
    acquisition._write_exclusive_json(path, record)
    collisions.add(record)
    attempt['outcome'] = 'accepted'
    state['final_status'] = 'accepted'
    state['final_reason'] = None
    state['accepted_work_id'] = record['identity']['candidate']['work_id']
    state['abstract_sha256'] = record['abstract']['sha256']
    state['accepted_source'] = SOURCE_ID
    return None


def run(audit_path: Path | str, out_dir: Path | str, *, limit: int = 20,
        max_papers: int = 200, rate: float = 1.0, timeout: float = 15.0,
        max_seconds: float = 300.0, years: tuple[int, ...] | None = None,
        corpus_path: Path | str | None = None, transport=None,
        clock=time.monotonic, sleeper=time.sleep, dry_run: bool = False,
        resume_after_stop: bool = False) -> dict:
    """Run one bounded KR publisher acquisition pass."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise KrError('limit must be a nonnegative integer')
    if isinstance(max_papers, bool) or not isinstance(max_papers, int) \
            or max_papers <= 0:
        raise KrError('max_papers must be a positive integer')
    if not (1.0 <= timeout <= 15.0):
        raise KrError('timeout must be in [1, 15] seconds')
    if not (0 < rate <= 1.0):
        raise KrError('rate must be in (0, 1] requests/second')
    if (isinstance(max_seconds, bool)
            or not isinstance(max_seconds, (int, float))
            or not math.isfinite(max_seconds) or max_seconds <= 0):
        raise KrError('max_seconds must be finite and positive')
    if years is not None:
        if not all(isinstance(year, int) and 1900 <= year <= 2100
                   for year in years):
            raise KrError('years must contain integers in [1900, 2100]')

    config = protocol_defaults()
    audit = acquisition.load_audit(audit_path)
    document = audit['document']
    corpus = (load_corpus_covered(corpus_path)
              if corpus_path is not None else None)
    recovered = set(audit['recovered_ids'])
    corpus_covered = set(corpus['covered_ids']) if corpus else set()
    year_filter = set(years) if years else None

    all_kr = []
    for paper in audit['pending']:
        venue = paper.get('venue')
        if not isinstance(venue, str):
            continue
        if normalize_venue(venue, config) != 'kr':
            continue
        all_kr.append(paper)

    pending = [paper for paper in all_kr
               if paper['id'] not in recovered
               and paper['id'] not in corpus_covered
               and (year_filter is None or paper.get('year') in year_filter)]
    ordered = acquisition.order_pending(pending,
                                        document.get('pending_priority'))
    selected = ordered[:max_papers]
    papers_by_id = {item['paper']['id']: item['paper']
                    for item in selected}

    out_path = Path(out_dir)
    try:
        out_path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise KrError(f'cannot create output directory {out_path}: {exc}') from exc
    existing_units = acquisition.load_response_units(out_path)
    existing_accepted = acquisition.load_accepted_records(out_path)
    collisions = acquisition._CollisionIndex(existing_accepted)

    states: dict[str, dict] = {}
    for item in selected:
        paper = item['paper']
        prior = existing_accepted.get(paper['id'])
        if prior is not None and not acquisition._accepted_metadata_matches(
                prior, paper):
            raise acquisition.AcquisitionError(
                f'accepted record for {paper["id"]} conflicts with audit metadata')
        prior_paper = (prior or {}).get('paper') or {}
        if ('dataset' in prior_paper
                and prior_paper.get('dataset') != paper.get('dataset')):
            raise acquisition.AcquisitionError(
                f'accepted record for {paper["id"]} has a different dataset')
        states[paper['id']] = {
            'paper': paper,
            'ordered': item,
            'attempts': [],
            'stale_units': [],
            'source_errors': [],
            'evaluation': None,
            'final_status': 'already_accepted' if prior else None,
            'final_reason': None,
            'not_attempted_reason': None,
            'accepted_work_id': ((prior or {}).get('identity') or {}).get(
                'candidate', {}).get('work_id'),
            'abstract_sha256': (prior or {}).get('abstract', {}).get('sha256'),
            'accepted_source': ((prior or {}).get('source') or {}).get(
                'source_id'),
            'expected_url': None,
            'index_year': paper.get('year'),
            'related_ids': None,
        }

    budget = acquisition.Budget(limit, max_seconds, rate, clock=clock,
                                sleeper=sleeper)
    if transport is None:
        max_bytes = int(config['content']['max_response_bytes'])
        transport = acquisition.HTTPTransport(
            allowed_hosts=(KR_HOST,), max_bytes=max_bytes)

    reused_request_ids: set[str] = set()
    request_log: list[dict] = []
    observed_stops: list[dict] = []
    fresh_requests = 0
    stop_reason: str | None = None
    stop_detail: str | None = None

    # 1. Reuse immutable page units for the selected papers.  A unit whose
    # stored query metadata describes another paper row is not reused; the
    # request id includes that metadata, so a changed row produces a new unit.
    page_units_by_paper: dict[str, list[dict]] = defaultdict(list)
    for path, unit in existing_units:
        if unit.get('source') != SOURCE_ID:
            continue
        if unit.get('source_kind') != 'kr-paper':
            continue
        for lookup in unit.get('lookups') or ():
            if not isinstance(lookup, dict):
                continue
            if lookup.get('kind') != 'kr-paper':
                continue
            paper_id = lookup.get('paper_id')
            if isinstance(paper_id, str):
                page_units_by_paper[paper_id].append(unit)

    for paper_id in sorted(page_units_by_paper):
        state = states.get(paper_id)
        paper = papers_by_id.get(paper_id)
        if state is None or paper is None:
            continue
        if state['final_status'] in ('accepted', 'already_accepted'):
            continue
        for unit in sorted(page_units_by_paper[paper_id],
                           key=lambda item: item['request_id']):
            reason = page_unit_reuse_reason(unit, paper)
            if reason is not None:
                state['stale_units'].append({
                    'request_id': unit.get('request_id'),
                    'response_file': f'responses/{unit["request_id"]}.json',
                    'http_status': unit.get('status'),
                    'url': unit.get('url'),
                    'reason': reason,
                })
                continue
            reuse_id = unit['request_id']
            reused_request_ids.add(reuse_id)
            request_log.append({
                'request_id': reuse_id,
                'source_id': SOURCE_ID,
                'kind': 'kr-paper',
                'url': unit.get('url'),
                'http_status': unit.get('status'),
                'stop_reason': _unit_stop(unit),
                'response_file': f'responses/{reuse_id}.json',
                'body_sha256': unit.get('body_sha256'),
                'retrieved_at': unit.get('retrieved_at'),
                'reused': True,
                'lookups': len(unit.get('lookups') or ()),
            })
            stop = _apply_page_unit(unit, paper, state, config, out_path,
                                    collisions, commit=not dry_run,
                                    reused=True)
            if stop is not None:
                observed_stops.append({
                    'request_id': reuse_id,
                    'source_id': SOURCE_ID,
                    'kind': 'kr-paper',
                    'status': unit.get('status'),
                    'stop_reason': stop,
                })
            if state['final_status'] in ('accepted', 'already_accepted',
                                         'would_accept'):
                break

    needed_years = sorted({
        state['paper']['year'] for state in states.values()
        if isinstance(state['paper'].get('year'), int)
        and 1900 <= state['paper']['year'] <= 2100
        and state['final_status'] not in (
            'already_accepted', 'accepted', 'would_accept', 'rejected')})

    # 2. Reuse immutable per-year index units, then parse discovery.
    index_units: dict[int, dict] = {}
    discoveries: dict[int, dict] = {}
    index_errors: dict[int, str] = {}
    for path, unit in existing_units:
        if unit.get('source') != SOURCE_ID:
            continue
        for year in needed_years:
            if index_unit_reuse_reason(unit, year) is not None:
                continue
            index_units.setdefault(year, unit)
    for year in sorted(index_units):
        unit = index_units[year]
        reused_request_ids.add(unit['request_id'])
        request_log.append({
            'request_id': unit['request_id'],
            'source_id': SOURCE_ID,
            'kind': 'kr-index',
            'url': unit.get('url'),
            'http_status': unit.get('status'),
            'stop_reason': _unit_stop(unit),
            'response_file': f'responses/{unit["request_id"]}.json',
            'body_sha256': unit.get('body_sha256'),
            'retrieved_at': unit.get('retrieved_at'),
            'reused': True,
            'lookups': len(unit.get('lookups') or ()),
        })
        stop = _unit_stop(unit)
        if stop is not None:
            observed_stops.append({
                'request_id': unit['request_id'],
                'source_id': SOURCE_ID,
                'kind': 'kr-index',
                'status': unit.get('status'),
                'stop_reason': stop,
            })
            continue
        if unit.get('status') != 200:
            index_errors[year] = f'http-{unit.get("status")}'
            continue
        if unit.get('parse_error'):
            index_errors[year] = str(unit['parse_error'])
            continue
        body_text = unit.get('body_text')
        if not isinstance(body_text, str):
            index_errors[year] = 'body-missing'
            continue
        try:
            discoveries[year] = discover_index(body_text, year)
        except Exception as exc:  # defensive: never accept a malformed index
            index_errors[year] = f'index-parse-error:{type(exc).__name__}'

    prior_stops = observed_stops
    if prior_stops and not resume_after_stop:
        stop_reason = 'prior-stop-recorded'
        stop_detail = prior_stops[0]['stop_reason']
    if dry_run:
        stop_reason = stop_reason or 'dry-run'
    if limit == 0:
        stop_reason = stop_reason or 'request-limit-zero'

    # 3. Request missing per-year indexes.
    for year in needed_years:
        if stop_reason is not None:
            break
        if year in index_units or year in index_errors:
            continue
        if not budget.can_start():
            break
        spec = build_index_spec(year)
        unit = _execute_spec(spec, budget, transport, out_path, timeout)
        if unit is None:
            break
        fresh = bool(unit.pop('_fresh', False))
        if fresh:
            fresh_requests += 1
        else:
            reused_request_ids.add(unit['request_id'])
        index_units[year] = unit
        request_log.append({
            'request_id': unit['request_id'],
            'source_id': SOURCE_ID,
            'kind': 'kr-index',
            'url': unit.get('url'),
            'http_status': unit.get('status'),
            'stop_reason': _unit_stop(unit),
            'response_file': f'responses/{unit["request_id"]}.json',
            'body_sha256': unit.get('body_sha256'),
            'retrieved_at': unit.get('retrieved_at'),
            'reused': not fresh,
            'lookups': len(unit.get('lookups') or ()),
        })
        stop = _unit_stop(unit)
        if stop is not None:
            stop_reason = stop
            body = unit.get('body_text') or ''
            stop_detail = body[:500] if body else stop
            break
        if unit.get('status') != 200:
            index_errors[year] = f'http-{unit.get("status")}'
            continue
        if unit.get('parse_error'):
            index_errors[year] = str(unit['parse_error'])
            continue
        body_text = unit.get('body_text')
        if not isinstance(body_text, str):
            index_errors[year] = 'body-missing'
            continue
        try:
            discoveries[year] = discover_index(body_text, year)
        except Exception as exc:
            index_errors[year] = f'index-parse-error:{type(exc).__name__}'

    # 4. Request missing paper pages for unambiguous index matches.
    for item in selected:
        paper = item['paper']
        state = states[paper['id']]
        if state['final_status'] in ('accepted', 'already_accepted',
                                     'would_accept'):
            continue
        if state['final_status'] == 'rejected':
            continue
        if stop_reason is not None:
            state['not_attempted_reason'] = (
                f'not-attempted:source-stopped:{stop_reason}')
            continue
        title_kind, _ = acquisition.title_class(paper.get('title', ''))
        if title_kind in ('proceedings', 'missing'):
            state['not_attempted_reason'] = (
                f'not-attempted:title-class:{title_kind}')
            continue
        year = paper.get('year')
        if not isinstance(year, int) or not 1900 <= year <= 2100:
            state['not_attempted_reason'] = 'not-attempted:missing-year'
            continue
        discovery = discoveries.get(year)
        if discovery is None:
            reason = index_errors.get(year, 'index-unavailable')
            state['not_attempted_reason'] = (
                f'not-attempted:index-unavailable:{reason}')
            continue
        url, reason = select_index_link(discovery, paper)
        if reason is not None:
            state['not_attempted_reason'] = f'not-attempted:{reason}'
            continue
        state['expected_url'] = url
        if not budget.can_start():
            state['not_attempted_reason'] = 'not-attempted:budget-exhausted'
            continue
        spec = build_page_spec(paper, url, index_units.get(year))
        unit = _execute_spec(spec, budget, transport, out_path, timeout)
        if unit is None:
            state['not_attempted_reason'] = 'not-attempted:budget-exhausted'
            break
        fresh = bool(unit.pop('_fresh', False))
        if fresh:
            fresh_requests += 1
        else:
            reused_request_ids.add(unit['request_id'])
        request_log.append({
            'request_id': unit['request_id'],
            'source_id': SOURCE_ID,
            'kind': 'kr-paper',
            'url': unit.get('url'),
            'http_status': unit.get('status'),
            'stop_reason': _unit_stop(unit),
            'response_file': f'responses/{unit["request_id"]}.json',
            'body_sha256': unit.get('body_sha256'),
            'retrieved_at': unit.get('retrieved_at'),
            'reused': not fresh,
            'lookups': len(unit.get('lookups') or ()),
        })
        stop = _apply_page_unit(unit, paper, state, config, out_path,
                                collisions, commit=not dry_run,
                                reused=not fresh)
        if stop is not None:
            stop_reason = stop
            body = unit.get('body_text') or ''
            stop_detail = body[:500] if body else stop
            break

    if stop_reason is None and not budget.can_start():
        stop_reason = 'budget-exhausted'

    accepted_after = acquisition.load_accepted_records(out_path)
    pending_remaining = []
    per_paper = []
    failures = Counter()
    for item in selected:
        paper = item['paper']
        state = states[paper['id']]
        if paper['id'] in accepted_after:
            state['final_status'] = (
                'already_accepted'
                if state['final_status'] == 'already_accepted' else 'accepted')
        elif state['final_status'] not in ('rejected', 'would_accept'):
            if state['attempts'] and state.get('evaluation') is None:
                if state.get('source_errors'):
                    state['final_status'] = 'rejected'
                    state['final_reason'] = (
                        'source-error:' + state['source_errors'][-1])
                else:
                    state['final_status'] = 'rejected'
                    state['final_reason'] = 'no-usable-source-result'
            elif state.get('evaluation') is not None:
                state['final_status'] = 'rejected'
                state['final_reason'] = _state_reason(
                    {**state, 'final_status': 'rejected',
                     'final_reason': None})
            else:
                if stop_reason and stop_reason != 'budget-exhausted':
                    state['not_attempted_reason'] = (
                        f'not-attempted:source-stopped:{stop_reason}')
                elif stop_reason == 'budget-exhausted':
                    state['not_attempted_reason'] = (
                        'not-attempted:budget-exhausted')
                elif state.get('not_attempted_reason') is None:
                    state['not_attempted_reason'] = 'not-attempted:no-attempt'
                state['final_status'] = 'not_attempted'
        reason = _state_reason(state)
        if state['final_status'] in ('accepted', 'already_accepted'):
            failures['accepted'] += 1
        elif state['final_status'] == 'would_accept':
            failures['would_accept'] += 1
            pending_remaining.append(acquisition.six_fields(paper))
        else:
            failures[str(reason)] += 1
            pending_remaining.append(acquisition.six_fields(paper))
        per_paper.append({
            'id': paper['id'],
            'queue_rank': item['queue_rank'],
            'status': state['final_status'],
            'reason': reason,
            'prior_state': item['prior_state'],
            'identifier_class': item['identifier_class'],
            'title_class': item['title_class'],
            'index_year': state.get('index_year'),
            'expected_url': state.get('expected_url'),
            'attempts': state['attempts'],
            'stale_units': state['stale_units'],
            'evaluation_status': (state.get('evaluation') or {}).get('status'),
            'accepted_work_id': state.get('accepted_work_id'),
            'abstract_sha256': state.get('abstract_sha256'),
            'accepted_source': state.get('accepted_source'),
            'related_ids': state.get('related_ids'),
        })

    for item in ordered[len(selected):]:
        paper = item['paper']
        if paper['id'] in accepted_after:
            status, reason = 'already_accepted', None
            failures['accepted'] += 1
        else:
            status, reason = 'not_attempted', 'not-attempted:max-papers'
            failures[reason] += 1
            pending_remaining.append(acquisition.six_fields(paper))
        per_paper.append({
            'id': paper['id'],
            'queue_rank': item['queue_rank'],
            'status': status,
            'reason': reason,
            'prior_state': item['prior_state'],
            'identifier_class': item['identifier_class'],
            'title_class': item['title_class'],
            'index_year': paper.get('year'),
            'expected_url': None,
            'attempts': [],
            'stale_units': [],
            'evaluation_status': None,
            'accepted_work_id': None,
            'abstract_sha256': None,
            'accepted_source': None,
            'related_ids': None,
        })

    pending_remaining.sort(key=lambda item: acquisition._id_key(item['id']))
    index_summary = {}
    for year in needed_years:
        unit = index_units.get(year)
        discovery = discoveries.get(year) or {}
        index_summary[str(year)] = {
            'year': year,
            'url': index_url(year),
            'request_id': unit.get('request_id') if unit else None,
            'response_file': (
                f'responses/{unit["request_id"]}.json' if unit else None),
            'http_status': unit.get('status') if unit else None,
            'body_sha256': unit.get('body_sha256') if unit else None,
            'discovered_links': len(discovery.get('links') or ()),
            'ambiguous_titles': len(discovery.get('ambiguous_titles') or {}),
            'ambiguous_title_samples': list(
                (discovery.get('ambiguous_titles') or {}).keys())[:20],
            'ignored_links': discovery.get('ignored_count', 0),
            'error': index_errors.get(year),
        }

    coverage = _coverage_counts(accepted_after)
    summary = {
        'schema_version': SUMMARY_SCHEMA,
        'kind': 'label-free KR publisher metadata acquisition summary',
        'protocol_version': KR_VERSION,
        'created_utc': acquisition.now_utc(),
        'inputs': {
            'audit': {
                'path': audit['path'],
                'sha256': audit['sha256'],
                'size_bytes': audit['size_bytes'],
                'schema_version': document.get('schema_version'),
                'kind': document.get('kind'),
                'created_utc': document.get('created_utc'),
                'pending_count': len(audit['pending']),
            },
            'corpus': ({
                'path': corpus['path'],
                'sha256': corpus['sha256'],
                'size_bytes': corpus['size_bytes'],
                'papers': corpus['papers'],
                'covered_count': corpus['covered_count'],
            } if corpus else None),
            'config': {
                'protocol_version': config.get('protocol_version'),
                'match_policy': MATCH_POLICY,
                'content_version': CONTENT_VERSION,
                'config_fingerprint': fingerprint(config),
                'content_limits': config.get('content'),
            },
        },
        'policy': {
            'source_id': SOURCE_ID,
            'provider': SOURCE_DOCUMENTATION['provider'],
            'base_url': KR_BASE,
            'matching_policy': MATCH_POLICY,
            'content_policy_version': CONTENT_VERSION,
            'request_kinds': ['kr-index', 'kr-paper'],
            'allowed_hosts': [KR_HOST],
            'https_only': True,
            'redirects_followed': False,
            'pdf_or_fulltext_download': False,
            'external_llm_used': False,
            'api_keys_used': False,
            'billing_activation': False,
            'labels_read': False,
            'anonymous_only': True,
            'rate_limit_requests_per_second': rate,
            'request_timeout_seconds': timeout,
            'overall_budget_seconds': max_seconds,
            'request_count_limit': limit,
            'max_papers': max_papers,
            'year_filter': sorted(year_filter) if year_filter else None,
            'abstract_source': 'original HTML Abstract section only',
            'abstract_fallbacks': [],
            'license_status': KR_LICENSE['license_status'],
        },
        'run': {
            'budget_remaining': budget.remaining,
            'elapsed_seconds': round(budget.clock() - budget.started, 3),
            'requests_attempted': fresh_requests,
            'requests_reused': len(reused_request_ids),
            'reused_request_ids': sorted(reused_request_ids),
            'response_units_total': len(existing_units) + fresh_requests,
            'papers_selected': len(selected),
            'papers_with_attempts': sum(
                1 for item in selected
                if states[item['paper']['id']]['attempts']),
            'stop_reason': stop_reason,
            'stop_detail': stop_detail,
            'prior_stops': prior_stops,
            'request_log': request_log,
        },
        'indexes': index_summary,
        'accepted_count': len(accepted_after),
        'new_accepted_count': sum(
            1 for paper_id in accepted_after
            if paper_id not in existing_accepted),
        **coverage,
        'audit_pending_count': len(audit['pending']),
        'kr_pending_count': len(all_kr),
        'recovered_excluded_count': len([paper for paper in all_kr
                                         if paper['id'] in recovered]),
        'corpus_excluded_count': len([paper for paper in all_kr
                                      if paper['id'] in corpus_covered]),
        'year_excluded_count': len([paper for paper in all_kr
                                    if paper['id'] not in recovered
                                    and paper['id'] not in corpus_covered
                                    and year_filter is not None
                                    and paper.get('year') not in year_filter]),
        'pending_input_count': len(pending),
        'pending_remaining_count': len(pending_remaining),
        'pending_remaining': pending_remaining,
        'failure_counts': dict(sorted(failures.items())),
        'per_paper': per_paper,
        'queue': {
            'order': [item['paper']['id'] for item in ordered],
            'reasons': {
                item['paper']['id']: {
                    'queue_rank': item['queue_rank'],
                    'prior_state': item['prior_state'],
                    'identifier_class': item['identifier_class'],
                    'title_class': item['title_class'],
                } for item in ordered
            },
        },
        'source_provenance': SOURCE_DOCUMENTATION,
        'notes': [
            'Only pending audit rows whose venue normalizes to kr are considered.',
            'Discovery uses normalized titles on the official per-year index; '
            'duplicate or ambiguous index titles are skipped, never guessed.',
            'The index year is the audit row year; a page publication date '
            'one year away is still judged by the existing offset rule.',
            'A page is accepted only through the existing abstract-match-v1 '
            'title/year/venue/author/DOI gates and screen_content.',
            'The canonical proceedings.kr.org URL is the work id; no OpenAlex '
            'or Semantic Scholar identity is claimed.',
            'The truncated meta description, scripts, PDFs and generated '
            'summaries are never used as abstract text.',
            'HTTP 401/402/403/429/451, redirects, 5xx and transport failures '
            'stop the run without retry or bypass.',
            'The publisher page states an IJCAI copyright notice; no CC0 or '
            'other open license is asserted for the abstract text.',
            'Coverage improvement is metadata evidence only and makes no '
            'model-score claim.',
        ],
    }
    acquisition._assert_no_label_fields(summary, 'summary')
    acquisition._replace_json(out_path / 'summary.json', summary)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Bounded label-free KR proceedings abstract recovery.')
    parser.add_argument('--input', required=True,
                        help='metadata-audit.json produced by the audit worker')
    parser.add_argument('--out', required=True,
                        help='new KR acquisition directory (never a frozen one)')
    parser.add_argument('--corpus', default=None,
                        help='optional current metadata corpus used only to '
                             'skip already-covered paper IDs')
    parser.add_argument('--years', default=None,
                        help='optional comma-separated publication years')
    parser.add_argument('--limit', type=int, default=20,
                        help='maximum new HTTP requests this run (default 20)')
    parser.add_argument('--max-papers', type=int, default=200,
                        help='maximum pending KR rows considered this run')
    parser.add_argument('--rate', type=float, default=1.0,
                        help='requests per second (0 < rate <= 1)')
    parser.add_argument('--timeout', type=float, default=15.0,
                        help='per-request timeout seconds (<= 15)')
    parser.add_argument('--max-seconds', type=float, default=300.0,
                        help='finite overall wall-clock budget')
    parser.add_argument('--dry-run', action='store_true',
                        help='plan/reuse only; make no new HTTP requests')
    parser.add_argument('--resume-after-stop', action='store_true',
                        help='allow new requests after a previously recorded '
                             'stop; recorded units are never retried')
    return parser.parse_args(argv)


def _parse_years(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    years = []
    for item in value.split(','):
        item = item.strip()
        if not item:
            raise KrError('empty year in --years')
        try:
            year = int(item)
        except ValueError as exc:
            raise KrError(f'invalid year {item!r}') from exc
        if not 1900 <= year <= 2100:
            raise KrError(f'year out of range: {year}')
        years.append(year)
    return tuple(sorted(set(years)))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        years = _parse_years(args.years)
        summary = run(
            args.input, args.out, limit=args.limit,
            max_papers=args.max_papers, rate=args.rate, timeout=args.timeout,
            max_seconds=args.max_seconds, years=years,
            corpus_path=args.corpus, dry_run=args.dry_run,
            resume_after_stop=args.resume_after_stop)
    except (KrError, acquisition.AcquisitionError) as exc:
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
