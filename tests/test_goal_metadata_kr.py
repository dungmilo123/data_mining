"""Focused no-network tests for scripts/goal_metadata_kr.py.

The tests exercise the consumer-visible publisher contract: discovery from the
per-year index, duplicate-title refusal, complete ``citation_author`` and
original Abstract extraction, the existing match/content gates, stale/tampered
cache handling, bounded stop behavior and compatibility with
``goal_metadata_corpus.validate_accepted_record``.

No test opens a socket, downloads a page, runs a model or reads a label.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

import goal_metadata_acquire as acquire  # noqa: E402
import goal_metadata_corpus as corpus  # noqa: E402
import goal_metadata_kr as kr  # noqa: E402
from reading_priority.abstract_enrichment.config import (  # noqa: E402
    protocol_defaults)

CONFIG = protocol_defaults()
PAGE_URL = 'https://proceedings.kr.org/2020/1/'
INDEX_URL = 'https://proceedings.kr.org/2020/'
TITLE = 'Inputs, Outputs, and Composition in the Logic of Information Flows'
AUTHORS = [
    'Heba Aamer', 'Bart Bogaerts', 'Dimitri Surinx', 'Eugenia Ternovska',
    'Jan Van den Bussche',
]
DOI = '10.24963/kr.2020/1'
EXPECTED_ABSTRACT = (
    'The logic of information flows framework models procedural tasks in a '
    'declarative and logic-based fashion. This paragraph is long enough to '
    'pass the twenty token quality screen and it contains nested markup. Our '
    'second contribution studies composition with CO2 notation and x+y '
    'expressions, plus bold emphasis.')

PAGE_HTML = f'''<!DOCTYPE html>
<html lang="en"><head>
<meta charSet="utf-8"/>
<title>{TITLE} @KR2020</title>
<link rel="canonical" href="{PAGE_URL}"/>
<meta name="citation_title" content="{TITLE}"/>
<meta content="Heba Aamer" name="citation_author"/>
<meta content="Universiteit Hasselt" name="citation_author_institution"/>
<meta content="Bart Bogaerts" name="citation_author"/>
<meta content="Vrije Universiteit Brussel" name="citation_author_institution"/>
<meta content="Dimitri Surinx" name="citation_author"/>
<meta content="Universiteit Hasselt" name="citation_author_institution"/>
<meta content="Eugenia Ternovska" name="citation_author"/>
<meta content="Simon Fraser University" name="citation_author_institution"/>
<meta content="Jan Van den Bussche" name="citation_author"/>
<meta content="Universiteit Hasselt" name="citation_author_institution"/>
<meta name="citation_publication_date" content="2020/07/09"/>
<meta name="citation_doi" content="{DOI}"/>
<meta name="citation_journal_abbrev" content="KR"/>
<meta name="citation_journal_title" content="Proceedings of the International Conference on Principles of Knowledge Representation and Reasoning"/>
<meta name="citation_conference_title" content="Proceedings of the 17th International Conference on Principles of Knowledge Representation and Reasoning"/>
<meta name="description" content="TRUNCATED DESCRIPTION MUST NEVER BE USED AS ABSTRACT TEXT"/>
<script>window.__DATA__ = "TRUNCATED SCRIPT MUST NEVER BE USED";</script>
</head><body>
<p>Copyright © 2020 International Joint Conferences on Artificial Intelligence Organization</p>
<h2>Keywords</h2><ol><li>keyword contamination</li></ol>
<h2>Abstract</h2>
<div>
<p>The <em>logic of information</em> flows framework models procedural tasks in a declarative and logic-based fashion. This paragraph is long enough to pass the twenty token quality screen and it contains nested markup.</p>
<p>Our second contribution studies composition with CO<sub>2</sub> notation and <math><mi>x</mi><mo>+</mo><mi>y</mi></math> expressions, plus <strong>bold</strong> emphasis.</p>
<script>var leak = "TRUNCATED SCRIPT INSIDE ABSTRACT";</script>
</div>
<h2>References</h2><p>reference contamination must not appear</p>
<footer>footer contamination must not appear</footer>
</body></html>'''

NO_ABSTRACT_HTML = PAGE_HTML.replace(
    '<h2>Abstract</h2>', '<h2>Summary</h2>').replace(
    '<h2>References</h2>', '<h2>Notes</h2>')

CROSS_HOST_CANONICAL_HTML = PAGE_HTML.replace(
    f'<link rel="canonical" href="{PAGE_URL}"/>',
    '<link rel="canonical" href="https://evil.example/2020/1/"/>')

INDEX_HTML = f'''<html><body>
<a href="/2020/1/">{TITLE}</a>
<a href="/2020/1/">{TITLE}</a>
<a href="/2020/2/">Duplicate Title Across Tracks</a>
<a href="/2020/3/">Duplicate Title Across Tracks</a>
<a href="https://proceedings.kr.org/2020/4/">A Fourth Paper With Unique Title</a>
<a href="/2020/1/kr2020-0001-aamer-et-al.pdf">PDF</a>
<a href="https://evil.example/2020/5/">Cross Host Paper</a>
<a href="/2019/9/">Wrong Year Paper</a>
<a href="https://proceedings.kr.org/2020/1/bibtex">BibTeX</a>
</body></html>'''


def paper(**overrides):
    row = {
        'id': '1',
        'title': TITLE,
        'venue': 'kr',
        'year': 2020,
        'authors': ', '.join(AUTHORS),
        'doi': DOI,
        'dataset': 'train',
    }
    row.update(overrides)
    return row


def page_for(html_text=PAGE_HTML, url=PAGE_URL):
    return kr.extract_page(html_text, url)


def unit_for(html_text=PAGE_HTML, row=None, url=PAGE_URL, *, request_id='r1',
             status=200, stop_reason=None, query_meta=None):
    row = row or paper()
    unit = {
        'schema_version': acquire.UNIT_SCHEMA,
        'kind': 'metadata-acquisition-response-unit',
        'request_id': request_id,
        'source': kr.SOURCE_ID,
        'source_kind': 'kr-paper',
        'method': 'GET',
        'url': url,
        'request_body': None,
        'request_fields': [],
        'lookups': [{'paper_id': row['id'], 'kind': 'kr-paper',
                     'lookup': url}],
        'query_meta': query_meta or {
            'paper_id': row['id'],
            'title_sha256': kr._title_sha256(row),
            'year': row['year'],
            'canonical_url': url,
            'index_year': row['year'],
        },
        'access_mode': 'anonymous',
        'status': status,
        'response_headers': {'content-type': 'text/html'},
        'body_sha256': acquire.sha256_text(html_text),
        'source_body_sha256': acquire.sha256_text(html_text),
        'redacted': False,
        'body': None,
        'body_text': html_text,
        'body_base64': None,
        'parse_error': None,
        'transport_error': None,
        'retrieved_at': '2026-10-30T00:00:00Z',
        'elapsed_seconds': 0.01,
        'stop_reason': stop_reason,
    }
    unit['checksum'] = acquire.unit_checksum(unit)
    return unit


def write_unit(out: Path, unit: dict) -> Path:
    path = out / 'responses' / f'{unit["request_id"]}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(unit, indent=2, sort_keys=True),
                    encoding='utf-8')
    return path


def write_accepted(out: Path, record: dict) -> Path:
    path = out / 'accepted' / f'{record["paper"]["id"]}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True),
                    encoding='utf-8')
    return path


def audit_document(pending):
    return {
        'schema_version': 1,
        'kind': 'label-free metadata audit',
        'created_utc': '2026-10-30T00:00:00Z',
        'pending': pending,
    }


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class ScriptedTransport:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def request(self, method, url, body, headers, timeout):
        self.calls.append(url)
        return self.handler(method, url, body, dict(headers))


class NoNetworkTransport:
    def __init__(self):
        self.calls = []

    def request(self, method, url, body, headers, timeout):
        self.calls.append(url)
        raise AssertionError(f'unexpected network request: {url}')


def response(body: bytes, status=200):
    return acquire.HttpResponse(status, {'content-type': 'text/html'}, body,
                                0.01)


def has_forbidden_key(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in acquire.FORBIDDEN_LABEL_KEYS:
                return True
            if has_forbidden_key(child):
                return True
    elif isinstance(value, list):
        return any(has_forbidden_key(child) for child in value)
    return False


class KrPageExtractionTests(unittest.TestCase):
    def test_all_authors_full_abstract_and_no_contamination(self):
        page = page_for()
        self.assertEqual(page['title'], TITLE)
        self.assertEqual(page['authors'], AUTHORS)
        self.assertEqual(page['year'], 2020)
        self.assertEqual(page['doi'], DOI)
        self.assertEqual(page['canonical_url'], PAGE_URL)
        self.assertIn('KR', page['venue_names'])
        self.assertEqual(
            page['copyright'],
            'Copyright © 2020 International Joint Conferences on '
            'Artificial Intelligence Organization')
        self.assertEqual(page['abstract_text'], EXPECTED_ABSTRACT)
        self.assertIsNone(page['abstract_reason'])
        self.assertTrue(page['meta_description_present'])
        for forbidden in ('TRUNCATED DESCRIPTION', 'TRUNCATED SCRIPT',
                          'keyword contamination', 'reference contamination',
                          'footer contamination'):
            self.assertNotIn(forbidden, page['abstract_text'])

    def test_missing_abstract_section_does_not_use_description_or_summary(self):
        page = page_for(NO_ABSTRACT_HTML)
        self.assertIsNone(page['abstract_text'])
        self.assertEqual(page['abstract_reason'], 'abstract-section-missing')
        self.assertNotIn('TRUNCATED DESCRIPTION',
                         str(page['abstract_text']))
        evaluation = kr.evaluate_page(paper(), page, CONFIG)
        self.assertEqual(evaluation['status'],
                         'matched-no-usable-abstract')
        self.assertEqual(evaluation['reason'], 'abstract-section-missing')

    def test_cross_host_canonical_is_refused(self):
        page = page_for(CROSS_HOST_CANONICAL_HTML)
        self.assertIsNone(page['canonical_url'])
        self.assertTrue(page['canonical_reason'].startswith('page:'))
        evaluation = kr.evaluate_page(paper(), page, CONFIG)
        self.assertEqual(evaluation['status'], 'identity-rejected')
        self.assertTrue(evaluation['reason'].startswith('canonical-url:'))

    def test_url_guards_refuse_http_foreign_pdf_and_wrong_index(self):
        self.assertEqual(
            kr.normalize_page_url('http://proceedings.kr.org/2020/1/')[0],
            None)
        self.assertEqual(
            kr.normalize_page_url(
                'https://evil.example/2020/1/')[1], 'page:cross-host')
        self.assertEqual(
            kr.normalize_page_url(
                'https://proceedings.kr.org/2020/1/paper.pdf')[1],
            'page:not-page-path')
        self.assertEqual(
            kr.normalize_index_url(
                'https://proceedings.kr.org/2020/1/')[1],
            'index:not-index-path')
        with self.assertRaises(kr.KrError):
            kr.build_page_spec(
                paper(),
                'https://proceedings.kr.org/2020/1/paper.pdf')
        with self.assertRaises(kr.KrError):
            kr.build_page_spec(paper(year=2019), PAGE_URL)


class KrDiscoveryTests(unittest.TestCase):
    def test_index_links_dedupe_and_ambiguous_titles_are_refused(self):
        discovery = kr.discover_index(INDEX_HTML, 2020)
        self.assertEqual(len(discovery['links']), 4)
        self.assertEqual(
            discovery['by_title'][kr.normalize_title(TITLE)],
            [PAGE_URL])
        duplicate = discovery['ambiguous_titles'][kr.normalize_title(
            'Duplicate Title Across Tracks')]
        self.assertEqual(len(duplicate), 2)
        self.assertEqual(
            kr.select_index_link(
                discovery,
                paper(title='Duplicate Title Across Tracks')),
            (None, 'ambiguous-index-title:2'))
        self.assertEqual(
            kr.select_index_link(discovery, paper()),
            (PAGE_URL, None))
        self.assertEqual(
            kr.select_index_link(
                discovery,
                paper(title='No Such Paper Exists Anywhere')),
            (None, 'no-index-match'))
        ignored = {entry['reason'] for entry in discovery['ignored']}
        self.assertIn('page:not-page-path', ignored)
        self.assertIn('page:cross-host', ignored)
        self.assertIn('different-year', ignored)


class KrIdentityTests(unittest.TestCase):
    def setUp(self):
        self.page = page_for()
        self.row = paper()

    def test_matching_page_uses_existing_document_confidence(self):
        evaluation = kr.evaluate_page(self.row, self.page, CONFIG)
        self.assertEqual(evaluation['status'], 'accepted-candidate')
        self.assertEqual(evaluation['decision']['confidence_class'],
                         'confirmed-doi-title-year')
        self.assertEqual(evaluation['candidate']['work_id'], PAGE_URL)
        self.assertEqual(evaluation['abstract']['text'], EXPECTED_ABSTRACT)

    def test_title_mismatch_is_rejected(self):
        evaluation = kr.evaluate_page(
            paper(title='An Entirely Different Paper About Semantics'),
            self.page, CONFIG)
        self.assertEqual(evaluation['status'], 'identity-rejected')
        self.assertIn(evaluation['reason'], (
            'fuzzy-or-different-title', 'insufficient-context'))

    def test_two_year_mismatch_is_rejected(self):
        evaluation = kr.evaluate_page(paper(year=2018), self.page, CONFIG)
        self.assertEqual(evaluation['status'], 'identity-rejected')
        self.assertEqual(evaluation['reason'], 'year-mismatch')

    def test_author_contradiction_is_rejected(self):
        evaluation = kr.evaluate_page(
            paper(authors='Someone Else, Another Person'), self.page, CONFIG)
        self.assertEqual(evaluation['status'], 'identity-rejected')
        self.assertEqual(evaluation['reason'], 'venue-or-author-contradiction')

    def test_doi_conflict_is_rejected(self):
        evaluation = kr.evaluate_page(
            paper(doi='10.1000/other'), self.page, CONFIG)
        self.assertEqual(evaluation['status'], 'identity-rejected')
        self.assertEqual(evaluation['reason'], 'doi-conflict')

    def test_existing_one_year_offset_rule_is_not_weakened(self):
        evaluation = kr.evaluate_page(paper(year=2019), self.page, CONFIG)
        self.assertEqual(evaluation['status'], 'accepted-candidate')
        self.assertEqual(evaluation['decision']['confidence_class'],
                         'confirmed-title-year-offset')
        with self.assertRaises(kr.KrError):
            kr.build_page_spec(paper(year=2019), PAGE_URL)


class KrAcceptedRecordTests(unittest.TestCase):
    def test_record_passes_existing_corpus_validation(self):
        row = paper()
        page = page_for()
        evaluation = kr.evaluate_page(row, page, CONFIG)
        unit = unit_for(row=row)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition-kr'
            write_unit(out, unit)
            record = kr.build_accepted_record(out, row, evaluation, page, unit)
            accepted_path = write_accepted(out, record)
            self.assertEqual(record['paper'], row)
            self.assertEqual(record['source']['source_id'], kr.SOURCE_ID)
            self.assertEqual(record['identity']['candidate']['work_id'],
                             PAGE_URL)
            self.assertEqual(record['license']['license_status'],
                             'uncertain-not-cc0')
            self.assertFalse(record['license']['open_license_claimed'])
            self.assertFalse(has_forbidden_key(record))
            provenance, reason = corpus.validate_accepted_record(
                accepted_path, record, row, 'train', out, CONFIG)
            self.assertIsNone(reason)
            self.assertEqual(provenance['origin'], 'accepted-acquisition')
            self.assertEqual(provenance['source_id'], kr.SOURCE_ID)
            self.assertEqual(
                provenance['raw']['response_unit_checksum'],
                unit['checksum'])
            self.assertEqual(
                provenance['raw']['response_body_sha256'],
                unit['body_sha256'])
            self.assertEqual(provenance['identity']['matched_work_id'],
                             PAGE_URL)
            self.assertIn('uncertain',
                          provenance['license']['license_status'])

    def test_tampered_body_and_accepted_checksum_are_rejected(self):
        row = paper()
        page = page_for()
        evaluation = kr.evaluate_page(row, page, CONFIG)
        unit = unit_for(row=row)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition-kr'
            unit_path = write_unit(out, unit)
            record = kr.build_accepted_record(out, row, evaluation, page, unit)
            accepted_path = write_accepted(out, record)
            self.assertEqual(len(acquire.load_response_units(out)), 1)
            tampered = json.loads(unit_path.read_text(encoding='utf-8'))
            tampered['body_text'] += ' tampered'
            unit_path.write_text(json.dumps(tampered), encoding='utf-8')
            with self.assertRaises(acquire.AcquisitionError):
                acquire.load_response_units(out)
            record['source']['response_checksum'] = '0' * 64
            provenance, reason = corpus.validate_accepted_record(
                accepted_path, record, row, 'train', out, CONFIG)
            self.assertIsNone(provenance)
            self.assertEqual(reason, 'source-response-checksum-mismatch')

    def test_stale_query_metadata_is_not_reused(self):
        row = paper()
        unit = unit_for(row=row)
        self.assertIsNone(kr.page_unit_reuse_reason(unit, row))
        self.assertEqual(
            kr.page_unit_reuse_reason(unit, paper(title='A New Title')),
            'stale-title')
        self.assertEqual(
            kr.page_unit_reuse_reason(unit, paper(year=2019)),
            'stale-year')
        stale_url = dict(unit)
        stale_url['url'] = 'https://evil.example/2020/1/'
        self.assertTrue(kr.page_unit_reuse_reason(
            stale_url, row).startswith('invalid-unit-url:'))
        stop_unit = unit_for(row=row, status=429,
                             stop_reason='http-429-rate-limit')
        self.assertEqual(kr._unit_stop(stop_unit), 'http-429-rate-limit')
        redirect_unit = unit_for(row=row, status=302)
        self.assertEqual(kr._unit_stop(redirect_unit),
                         'redirect-not-followed')


class KrRunTests(unittest.TestCase):
    def _write_audit(self, tmp: Path, pending):
        path = tmp / 'audit.json'
        path.write_text(json.dumps(audit_document(pending)), encoding='utf-8')
        return path

    def test_cached_run_accepts_once_and_second_run_makes_no_request(self):
        clock = FakeClock()

        def handler(method, url, body, headers):
            if url == INDEX_URL:
                return response(INDEX_HTML.encode('utf-8'))
            if url == PAGE_URL:
                return response(PAGE_HTML.encode('utf-8'))
            raise AssertionError(f'unexpected URL {url}')

        transport = ScriptedTransport(handler)
        with tempfile.TemporaryDirectory() as tmp:
            audit = self._write_audit(Path(tmp), [paper()])
            out = Path(tmp) / 'acquisition-kr'
            summary = kr.run(
                audit, out, limit=3, max_papers=1, rate=1.0, timeout=15.0,
                max_seconds=60.0, years=(2020,), transport=transport,
                clock=clock, sleeper=clock.sleep)
            self.assertEqual(transport.calls, [INDEX_URL, PAGE_URL])
            self.assertEqual(summary['accepted_count'], 1)
            self.assertEqual(summary['new_accepted_count'], 1)
            self.assertEqual(summary['pending_remaining_count'], 0)
            self.assertEqual(summary['run']['requests_attempted'], 2)
            self.assertIsNone(summary['run']['stop_reason'])
            accepted = json.loads(
                (out / 'accepted' / '1.json').read_text(encoding='utf-8'))
            self.assertEqual(accepted['paper'], paper())
            self.assertEqual(accepted['abstract']['text'], EXPECTED_ABSTRACT)
            self.assertFalse(has_forbidden_key(accepted))
            self.assertFalse(has_forbidden_key(summary))
            self.assertFalse(summary['policy']['labels_read'])

            no_network = NoNetworkTransport()
            second = kr.run(
                audit, out, limit=3, max_papers=1, rate=1.0, timeout=15.0,
                max_seconds=60.0, years=(2020,), transport=no_network,
                clock=FakeClock(), sleeper=lambda seconds: None)
            self.assertEqual(no_network.calls, [])
            self.assertEqual(second['accepted_count'], 1)
            self.assertEqual(second['new_accepted_count'], 0)
            self.assertEqual(second['run']['requests_attempted'], 0)
            self.assertEqual(second['pending_remaining_count'], 0)

    def test_429_stops_immediately_and_is_never_retried(self):
        clock = FakeClock()

        def handler(method, url, body, headers):
            if url == INDEX_URL:
                return response(INDEX_HTML.encode('utf-8'))
            if url == PAGE_URL:
                return response(b'rate limited', status=429)
            raise AssertionError(f'unexpected URL {url}')

        transport = ScriptedTransport(handler)
        with tempfile.TemporaryDirectory() as tmp:
            audit = self._write_audit(Path(tmp), [paper()])
            out = Path(tmp) / 'acquisition-kr'
            summary = kr.run(
                audit, out, limit=2, max_papers=1, rate=1.0, timeout=15.0,
                max_seconds=60.0, years=(2020,), transport=transport,
                clock=clock, sleeper=clock.sleep)
            self.assertEqual(transport.calls, [INDEX_URL, PAGE_URL])
            self.assertEqual(summary['run']['stop_reason'],
                             'http-429-rate-limit')
            self.assertEqual(summary['accepted_count'], 0)
            self.assertEqual(summary['pending_remaining_count'], 1)
            self.assertEqual(len(summary['run']['prior_stops']), 0)

            no_network = NoNetworkTransport()
            second = kr.run(
                audit, out, limit=2, max_papers=1, rate=1.0, timeout=15.0,
                max_seconds=60.0, years=(2020,), transport=no_network,
                clock=FakeClock(), sleeper=lambda seconds: None)
            self.assertEqual(no_network.calls, [])
            self.assertEqual(second['run']['stop_reason'],
                             'prior-stop-recorded')
            self.assertEqual(len(second['run']['prior_stops']), 1)
            self.assertEqual(second['run']['requests_attempted'], 0)

            no_network_resume = NoNetworkTransport()
            third = kr.run(
                audit, out, limit=2, max_papers=1, rate=1.0, timeout=15.0,
                max_seconds=60.0, years=(2020,), transport=no_network_resume,
                clock=FakeClock(), sleeper=lambda seconds: None,
                resume_after_stop=True)
            self.assertEqual(no_network_resume.calls, [])
            self.assertEqual(third['run']['stop_reason'],
                             'http-429-rate-limit')
            self.assertEqual(third['run']['requests_attempted'], 0)

    def test_stale_cached_page_is_ignored_and_refetched(self):
        clock = FakeClock()

        def handler(method, url, body, headers):
            if url == INDEX_URL:
                return response(INDEX_HTML.encode('utf-8'))
            if url == PAGE_URL:
                return response(PAGE_HTML.encode('utf-8'))
            raise AssertionError(f'unexpected URL {url}')

        transport = ScriptedTransport(handler)
        with tempfile.TemporaryDirectory() as tmp:
            audit = self._write_audit(Path(tmp), [paper()])
            out = Path(tmp) / 'acquisition-kr'
            stale = unit_for(row=paper(title='An Older Title'),
                             request_id='old', url=PAGE_URL)
            write_unit(out, stale)
            summary = kr.run(
                audit, out, limit=3, max_papers=1, rate=1.0, timeout=15.0,
                max_seconds=60.0, years=(2020,), transport=transport,
                clock=clock, sleeper=clock.sleep)
            self.assertEqual(transport.calls, [INDEX_URL, PAGE_URL])
            self.assertEqual(summary['accepted_count'], 1)
            self.assertEqual(summary['new_accepted_count'], 1)
            self.assertEqual(
                summary['per_paper'][0]['stale_units'][0]['reason'],
                'stale-title')
            self.assertEqual(
                summary['per_paper'][0]['status'], 'accepted')

    def test_ambiguous_index_title_makes_no_page_request(self):
        clock = FakeClock()

        def handler(method, url, body, headers):
            if url == INDEX_URL:
                return response(INDEX_HTML.encode('utf-8'))
            raise AssertionError(f'unexpected URL {url}')

        transport = ScriptedTransport(handler)
        with tempfile.TemporaryDirectory() as tmp:
            audit = self._write_audit(
                Path(tmp), [paper(title='Duplicate Title Across Tracks')])
            out = Path(tmp) / 'acquisition-kr'
            summary = kr.run(
                audit, out, limit=2, max_papers=1, rate=1.0, timeout=15.0,
                max_seconds=60.0, years=(2020,), transport=transport,
                clock=clock, sleeper=clock.sleep)
            self.assertEqual(transport.calls, [INDEX_URL])
            self.assertEqual(summary['accepted_count'], 0)
            self.assertEqual(summary['pending_remaining_count'], 1)
            self.assertEqual(
                summary['per_paper'][0]['reason'],
                'not-attempted:ambiguous-index-title:2')

    def test_corpus_skips_covered_ids_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit = self._write_audit(Path(tmp), [paper()])
            corpus_path = Path(tmp) / 'corpus.json'
            corpus_path.write_text(json.dumps({
                'schema_version': 1,
                'kind': 'reading-priority-metadata-corpus',
                'papers': [{**paper(), 'abstract': 'Already covered text.',
                            'abstract_sha256': 'a' * 64,
                            'abstract_provenance': {}}],
            }), encoding='utf-8')
            transport = NoNetworkTransport()
            summary = kr.run(
                audit, Path(tmp) / 'acquisition-kr', limit=2, max_papers=1,
                rate=1.0, timeout=15.0, max_seconds=60.0, years=(2020,),
                corpus_path=corpus_path, transport=transport,
                clock=FakeClock(), sleeper=lambda seconds: None)
            self.assertEqual(transport.calls, [])
            self.assertEqual(summary['pending_input_count'], 0)
            self.assertEqual(summary['corpus_excluded_count'], 1)
            self.assertEqual(summary['accepted_count'], 0)


class KrLabelBoundaryTests(unittest.TestCase):
    def test_audit_and_corpus_with_label_fields_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / 'audit.json'
            audit.write_text(json.dumps(audit_document(
                [{**paper(), 'Label': 5}])), encoding='utf-8')
            with self.assertRaises(acquire.AcquisitionError):
                acquire.load_audit(audit)
            corpus_path = Path(tmp) / 'corpus.json'
            corpus_path.write_text(json.dumps({
                'schema_version': 1,
                'papers': [{**paper(), 'abstract': 'text',
                            'Label': 5}],
            }), encoding='utf-8')
            with self.assertRaises(acquire.AcquisitionError):
                kr.load_corpus_covered(corpus_path)

    def test_summary_has_no_label_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / 'audit.json'
            audit.write_text(json.dumps(audit_document([paper()])),
                             encoding='utf-8')
            summary = kr.run(
                audit, Path(tmp) / 'acquisition-kr', limit=0, max_papers=1,
                rate=1.0, timeout=15.0, max_seconds=60.0, years=(2020,),
                transport=NoNetworkTransport(), clock=FakeClock(),
                sleeper=lambda seconds: None)
            self.assertFalse(has_forbidden_key(summary))
            self.assertFalse(summary['policy']['labels_read'])
            self.assertEqual(summary['run']['requests_attempted'], 0)


if __name__ == '__main__':
    unittest.main()
