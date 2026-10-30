"""Focused label-free tests for scripts/goal_metadata_acquire.py.

These tests never touch the network and never read labels.  They exercise the
consumer-visible contract: queue ordering, strict identity rejection, abstract
quality screening, immutable resume behavior and credential-free provenance.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import goal_metadata_acquire as acquire  # noqa: E402


LONG_ABSTRACT = (
    'This paper studies logic programming semantics and presents a new '
    'operational account with proofs, examples, and an evaluation of the '
    'resulting reasoning procedure for knowledge representation tasks.')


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
        parsed = json.loads(body.decode('utf-8')) if body else None
        self.calls.append({'method': method, 'url': url, 'body': parsed,
                           'headers': dict(headers), 'timeout': timeout})
        return self.handler(method, url, parsed, dict(headers))


def response(payload, status=200, headers=None):
    return acquire.HttpResponse(
        status, dict(headers or {}),
        json.dumps(payload).encode('utf-8'), 0.01)


def paper(paper_id='1', title='A Study of Logic Programming Semantics',
          venue='iclp', year=2020, authors='Alice Smith',
          doi='https://www.semanticscholar.org/paper/'
              + 'a' * 40, **extras):
    record = {'id': paper_id, 'title': title, 'venue': venue, 'year': year,
              'authors': authors, 'doi': doi}
    record.update(extras)
    return record


def paperhash(value):
    return acquire._s2_hash(value)


def audit_document(pending, priority=None):
    document = {
        'schema_version': 1,
        'kind': 'label-free metadata audit',
        'created_utc': '2026-10-29T00:00:00Z',
        'pending': pending,
        'coverage': {'overall': {'papers': len(pending), 'usable': 0,
                                 'missing': len(pending),
                                 'usable_fraction': 0.0}},
        'statuses': {'not_attempted_papers': len(pending)},
        'source_provenance': [{'source_id': 'baseline'}],
        's2_provenance': [{'source_id': 's2-baseline'}],
    }
    if priority is not None:
        document['pending_priority'] = priority
    return document


def inverted_index(text):
    index = {}
    for position, word in enumerate(text.split()):
        index.setdefault(word, []).append(position)
    return index


def openalex_work(work_id, title, year, abstract, *,
                  authors=('Alice Smith',),
                  venue='International Conference on Logic Programming',
                  doi=None):
    work = {
        'id': f'https://openalex.org/{work_id}',
        'display_name': title,
        'publication_year': year,
        'authorships': [{'author': {'display_name': name}}
                        for name in authors],
        'primary_location': {'source': {'display_name': venue}},
        'type': 'article',
        'topics': [{'display_name': 'Logic programming'}],
        'keywords': [{'display_name': 'Semantics'}],
        'referenced_works': ['https://openalex.org/W42'],
    }
    if abstract is not None:
        work['abstract_inverted_index'] = inverted_index(abstract)
    if doi is not None:
        work['doi'] = doi
    return work


def openalex_page(works, per_page=None):
    return {
        'meta': {'count': len(works),
                 'per_page': len(works) if per_page is None else per_page},
        'results': works,
    }


def write_references(path, identities, titles):
    document = {
        'source': 'unit-test OpenAlex references',
        'license': 'CC0',
        'source_sha256': '0' * 64,
        'snapshot_manifest_sha256': '1' * 64,
        'identities': dict(identities),
        'queries': [{'id': paper_id, 'title': title}
                    for paper_id, title in titles.items()],
        'selected_responses': {},
    }
    path.write_text(json.dumps(document), encoding='utf-8')
    return document


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()

    def _run(self, audit, transport, out, **kwargs):
        audit_path = Path(out).parent / 'audit.json'
        audit_path.write_text(json.dumps(audit), encoding='utf-8')
        options = {
            'limit': 2, 'max_papers': 10, 'batch_size': 10,
            'rate': 1.0, 'timeout': 15.0, 'max_seconds': 60.0,
            'transport': transport, 'clock': self.clock,
            'sleeper': self.clock.sleep, 'environ': {},
        }
        options.update(kwargs)
        return acquire.acquire(audit_path, out, **options)

    def test_queue_prior_state_and_research_title_ordering(self):
        pending = [
            paper('1', 'Proceedings 41st International Conference on Logic '
                       'Programming', doi='https://www.semanticscholar.org/'
                       'paper/' + 'a' * 40, **{'prior_state': 'unqueried'}),
            paper('2', 'A Genuine Research Paper About Semantics',
                  doi='10.1000/xyz', **{'prior_state': 'source_has_no_abstract'}),
            paper('3', 'A Genuine Research Paper About Semantics',
                  doi='10.1000/abc', **{'prior_state': 'unqueried'}),
            paper('4', 'Proceedings of the Workshop on Logic Programming',
                  doi='', **{'prior_state': 'unqueried'}),
        ]
        ordered = acquire.order_pending(pending, None)
        self.assertEqual([item['paper']['id'] for item in ordered],
                         ['3', '1', '4', '2'])
        reasons = ordered[0]['reasons']
        self.assertIn('prior_state:unqueried', reasons)
        self.assertIn('identifier:doi', reasons)
        self.assertIn('title_class:research', reasons)

    def test_pending_priority_fallback_uses_unqueried_first(self):
        pending = [
            paper('1', 'A Genuine Research Paper About Semantics',
                  doi='10.1000/first'),
            paper('2', 'Another Genuine Research Paper About Semantics',
                  doi='10.1000/second'),
        ]
        ordered = acquire.order_pending(pending, {
            'unqueried': ['2'],
            'source_exhausted': ['1'],
        })
        self.assertEqual([item['paper']['id'] for item in ordered],
                         ['2', '1'])
        self.assertEqual(ordered[0]['prior_state'], 'unqueried')
        self.assertEqual(ordered[1]['prior_state'], 'source_has_no_abstract')

    def test_audit_recovered_ids_are_excluded_from_queue(self):
        first = paper('1', 'A Genuine Research Paper About Semantics',
                      doi='10.1000/first')
        second = paper('2', 'Another Genuine Research Paper About Semantics',
                       doi='10.1000/second')
        document = audit_document([first, second])
        document['recovery'] = {'recovered_ids': ['1']}
        transport = ScriptedTransport(
            lambda *args: (_ for _ in ()).throw(
                AssertionError('no HTTP for a limit-zero plan')))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(document, transport, out, limit=0)
            self.assertEqual(summary['recovered_excluded_count'], 1)
            self.assertEqual(summary['audit_pending_count'], 2)
            self.assertEqual(summary['pending_input_count'], 1)
            self.assertEqual(summary['queue']['order'], ['2'])
            self.assertEqual(summary['pending_remaining_count'], 1)
            self.assertEqual(transport.calls, [])

    def test_batch_rejects_more_than_provider_limit(self):
        with self.assertRaises(acquire.AcquisitionError):
            acquire.build_s2_batch_spec(
                [{**paper(str(index)), '_s2_paperhash': f'{index:040x}',
                  '_batch_kind': 's2-paperhash'}
                 for index in range(1, 502)])

    def test_batch_accepts_strict_identity_and_writes_provenance(self):
        row = paper()
        digest = paperhash(row['doi'])
        payload = [{
            'paperId': digest,
            'title': row['title'],
            'abstract': LONG_ABSTRACT,
            'year': row['year'],
            'venue': 'International Conference on Logic Programming',
            'authors': [{'name': 'Alice Smith'}],
            'externalIds': {},
            'url': 'https://www.semanticscholar.org/paper/' + digest,
        }]

        def handler(method, url, body, headers):
            return response(payload)

        transport = ScriptedTransport(handler)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]), transport, out)
            self.assertEqual(summary['accepted_count'], 1)
            self.assertEqual(summary['new_accepted_count'], 1)
            self.assertEqual(summary['pending_remaining_count'], 0)
            self.assertEqual(len(transport.calls), 1)
            accepted = json.loads(
                (out / 'accepted' / '1.json').read_text(encoding='utf-8'))
            self.assertEqual(accepted['source']['source_id'], 'semantic-scholar')
            self.assertEqual(accepted['abstract']['text'], LONG_ABSTRACT)
            self.assertEqual(accepted['identity']['match_status'], 'confirmed')

    def test_wrong_year_is_rejected_not_accepted(self):
        row = paper()
        digest = paperhash(row['doi'])
        payload = [{
            'paperId': digest,
            'title': row['title'],
            'abstract': LONG_ABSTRACT,
            'year': row['year'] + 2,
            'venue': 'International Conference on Logic Programming',
            'authors': [{'name': 'Alice Smith'}],
            'externalIds': {},
        }]

        transport = ScriptedTransport(lambda *args: response(payload))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]), transport, out)
            self.assertEqual(summary['accepted_count'], 0)
            self.assertEqual(summary['pending_remaining_count'], 1)
            self.assertIn('identity-rejected:year-mismatch',
                          summary['per_paper'][0]['reason'])
            self.assertFalse((out / 'accepted').exists())

    def test_doi_lookup_requires_returned_doi_equality(self):
        row = paper(doi='10.1000/xyz')
        payload = [{
            'paperId': 'b' * 40,
            'title': row['title'],
            'abstract': LONG_ABSTRACT,
            'year': row['year'],
            'venue': 'International Conference on Logic Programming',
            'authors': [{'name': 'Alice Smith'}],
            'externalIds': {'DOI': '10.1000/different'},
        }]

        transport = ScriptedTransport(lambda *args: response(payload))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]), transport, out)
            self.assertEqual(summary['accepted_count'], 0)
            self.assertIn('identity-rejected:doi-lookup-conflict',
                          summary['per_paper'][0]['reason'])

    def test_missing_abstract_is_observed_not_invented(self):
        row = paper()
        digest = paperhash(row['doi'])
        payload = [{
            'paperId': digest,
            'title': row['title'],
            'abstract': None,
            'year': row['year'],
            'venue': 'International Conference on Logic Programming',
            'authors': [{'name': 'Alice Smith'}],
            'externalIds': {},
        }]

        transport = ScriptedTransport(lambda *args: response(payload))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]), transport, out,
                                limit=1)
            self.assertEqual(summary['accepted_count'], 0)
            self.assertEqual(summary['per_paper'][0]['reason'],
                             'source-abstract-null')
            self.assertTrue((out / 'responses').exists())
            self.assertEqual(
                len(list((out / 'responses').glob('*.json'))), 1)

    def test_provider_placeholder_is_rejected(self):
        row = paper()
        payload = [{
            'paperId': paperhash(row['doi']),
            'title': row['title'],
            'abstract': 'Abstract not available ' + LONG_ABSTRACT,
            'year': row['year'],
            'venue': 'International Conference on Logic Programming',
            'authors': [{'name': 'Alice Smith'}],
            'externalIds': {},
        }]
        transport = ScriptedTransport(lambda *args: response(payload))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]), transport, out, limit=1)
            self.assertEqual(summary['accepted_count'], 0)
            self.assertEqual(summary['per_paper'][0]['status'], 'rejected')


    def test_completed_unit_is_reused_without_new_http(self):
        row = paper(title='Proceedings of the Workshop on Semantics',
                    doi='https://www.semanticscholar.org/paper/'
                        + 'd' * 40)
        digest = paperhash(row['doi'])
        payload = [{
            'paperId': digest,
            'title': row['title'],
            'abstract': None,
            'year': row['year'],
            'venue': 'International Conference on Logic Programming',
            'authors': [{'name': 'Alice Smith'}],
            'externalIds': {},
        }]

        def handler(method, url, body, headers):
            return response(payload)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            first = self._run(audit_document([row]),
                              ScriptedTransport(handler), out, limit=1)
            self.assertEqual(first['run']['requests_attempted'], 1)

            def fail(*args):
                raise AssertionError('network must not be called on resume')

            second = self._run(audit_document([row]),
                               ScriptedTransport(fail), out, limit=1)
            self.assertEqual(second['run']['requests_attempted'], 0)
            self.assertEqual(second['run']['requests_reused'], 1)
            self.assertEqual(second['accepted_count'], 0)

    def test_rate_limit_stops_without_retry(self):
        row = paper()
        transport = ScriptedTransport(
            lambda *args: response({'message': 'too many requests'}, status=429))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]), transport, out,
                                limit=5)
            self.assertEqual(len(transport.calls), 1)
            self.assertEqual(summary['run']['stop_reason'],
                             'http-429-rate-limit')
            self.assertEqual(summary['accepted_count'], 0)

    def test_rate_limited_s2_can_complete_via_openalex_without_s2_retry(self):
        row = paper(doi='10.1000/xyz')
        limited = ScriptedTransport(
            lambda *args: response({'message': 'too many requests'}, status=429))

        def openalex_only(method, url, body, headers):
            if not url.startswith('https://api.openalex.org/'):
                raise AssertionError('a stopped provider must not be retried')
            inverted = {}
            for index, word in enumerate(LONG_ABSTRACT.split()):
                inverted.setdefault(word, []).append(index)
            return response({
                'id': 'https://openalex.org/W123',
                'doi': 'https://doi.org/10.1000/xyz',
                'display_name': row['title'],
                'publication_year': row['year'],
                'authorships': [{'author': {'display_name': 'Alice Smith'}}],
                'primary_location': {'source': {
                    'display_name': 'International Conference on Logic Programming'}},
                'abstract_inverted_index': inverted,
            })

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            stopped = self._run(audit_document([row]), limited, out)
            self.assertEqual(stopped['run']['stop_reason'], 'http-429-rate-limit')
            completed = self._run(audit_document([row]),
                                  ScriptedTransport(openalex_only), out,
                                  provider='openalex')
            self.assertEqual(completed['accepted_count'], 1)
            accepted = json.loads((out / 'accepted' / '1.json').read_text())
            self.assertEqual(accepted['source']['source_id'], 'openalex')

    def test_verified_paperhash_doi_bridge_preserves_original_identity(self):
        row = paper()
        s2 = [{
            'paperId': paperhash(row['doi']), 'title': row['title'],
            'year': row['year'], 'abstract': None,
            'venue': 'International Conference on Logic Programming',
            'authors': [{'name': 'Alice Smith'}],
            'externalIds': {'DOI': '10.1000/xyz'},
        }]

        def handler(method, url, body, headers):
            if '/paper/batch' in url:
                return response(s2)
            if '/works/doi:10.1000/xyz' not in url:
                raise AssertionError('verified DOI should precede title search')
            inverted = {}
            for index, word in enumerate(LONG_ABSTRACT.split()):
                inverted.setdefault(word, []).append(index)
            return response({
                'id': 'https://openalex.org/W123',
                'doi': 'https://doi.org/10.1000/xyz',
                'display_name': row['title'], 'publication_year': row['year'],
                'authorships': [{'author': {'display_name': 'Alice Smith'}}],
                'primary_location': {'source': {
                    'display_name': 'International Conference on Logic Programming'}},
                'abstract_inverted_index': inverted,
            })

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]),
                                ScriptedTransport(handler), out, limit=2)
            self.assertEqual(summary['accepted_count'], 1)
            accepted = json.loads((out / 'accepted' / '1.json').read_text())
            self.assertEqual(accepted['paper']['doi'], row['doi'])
            self.assertEqual(accepted['source']['source_id'], 'openalex')

    def test_missing_s2_work_falls_back_to_openalex_doi(self):
        row = paper(doi='10.1000/xyz')
        words = LONG_ABSTRACT.split()

        def handler(method, url, body, headers):
            if '/paper/batch' in url:
                return response([None])
            if '/works/doi:' not in url:
                raise AssertionError(f'unexpected URL {url}')
            inverted = {}
            for index, word in enumerate(words):
                inverted.setdefault(word, []).append(index)
            return response({
                'id': 'https://openalex.org/W123',
                'doi': 'https://doi.org/10.1000/xyz',
                'display_name': row['title'],
                'publication_year': row['year'],
                'authorships': [{'author': {'display_name': 'Alice Smith'}}],
                'primary_location': {'source': {
                    'display_name': 'International Conference on Logic '
                                     'Programming'}},
                'abstract_inverted_index': inverted,
            })

        transport = ScriptedTransport(handler)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]), transport, out,
                                limit=2)
            self.assertEqual(summary['accepted_count'], 1)
            accepted = json.loads(
                (out / 'accepted' / '1.json').read_text(encoding='utf-8'))
            self.assertEqual(accepted['source']['source_id'], 'openalex')
            self.assertEqual(accepted['abstract']['text'], LONG_ABSTRACT)
            self.assertIn('CC0', accepted['license']['data_license'])

    def test_credentials_are_never_persisted_or_echoed(self):
        row = paper(title='Proceedings of the Workshop on Semantics',
                    doi='https://www.semanticscholar.org/paper/'
                        + 'e' * 40)
        digest = paperhash(row['doi'])
        secret = 'super-secret-key'
        payload = [{
            'paperId': digest,
            'title': row['title'],
            'abstract': None,
            'year': row['year'],
            'venue': 'International Conference on Logic Programming',
            'authors': [{'name': 'Alice Smith'}],
            'externalIds': {},
            'echo': secret,
        }]

        transport = ScriptedTransport(lambda *args: response(payload))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(
                audit_document([row]), transport, out,
                use_env_keys=True,
                environ={'SEMANTIC_SCHOLAR_API_KEY': secret})
            self.assertEqual(summary['accepted_count'], 0)
            self.assertEqual(transport.calls[0]['headers']['x-api-key'], secret)
            for path in out.rglob('*.json'):
                self.assertNotIn(secret, path.read_text(encoding='utf-8'))
            summary_text = (out / 'summary.json').read_text(encoding='utf-8')
            self.assertNotIn(secret, summary_text)

    def test_title_route_skips_doi_phase_under_small_budget(self):
        rows = [
            paper('1', title='A Study of Logic Programming Semantics',
                  doi='10.1000/one'),
            paper('2', title='Another Study of Logic Programming Semantics',
                  doi='10.1000/two'),
        ]

        def handler(method, url, body, headers):
            if '/works/doi:' in url:
                raise AssertionError('title route must not issue DOI requests')
            decoded = unquote(urlsplit(url).query)
            for row in rows:
                if f'title.search:{row["title"]}' in decoded:
                    abstract = f'{LONG_ABSTRACT} Variant {row["id"]}.'
                    return response(openalex_page([
                        openalex_work(f'W{row["id"]}', row['title'],
                                      row['year'], abstract)]))
            raise AssertionError(f'unexpected title query {url}')

        transport = ScriptedTransport(handler)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            first = self._run(audit_document(rows), transport, out, limit=1,
                              provider='openalex', openalex_route='title')
            self.assertEqual(first['accepted_count'], 1)
            self.assertEqual(len(transport.calls), 1)
            self.assertIn('filter=title.search:', transport.calls[0]['url'])
            self.assertNotIn('/works/doi:', transport.calls[0]['url'])
            self.assertEqual(first['policy']['openalex_route'], 'title')

            second = self._run(audit_document(rows), transport, out, limit=1,
                               provider='openalex', openalex_route='title')
            self.assertEqual(second['accepted_count'], 2)
            self.assertEqual(len(transport.calls), 2)
            for call in transport.calls:
                self.assertNotIn('/works/doi:', call['url'])
                self.assertIn('filter=title.search:', call['url'])

    def test_explicit_title_route_precedes_provider_default_stages(self):
        row = paper('1', title='A Study of Logic Programming Semantics',
                    doi='10.1000/xyz')

        def handler(method, url, body, headers):
            if '/paper/batch' in url:
                raise AssertionError(
                    'title route must spend the first request on title search')
            if '/works/doi:' in url:
                raise AssertionError('title route must not issue a DOI request')
            return response(openalex_page([
                openalex_work('W1', row['title'], row['year'],
                              LONG_ABSTRACT)]))

        transport = ScriptedTransport(handler)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]), transport, out,
                                limit=1, openalex_route='title')
            self.assertEqual(summary['accepted_count'], 1)
            self.assertEqual(len(transport.calls), 1)
            self.assertIn('filter=title.search:',
                          transport.calls[0]['url'])

    def test_work_id_batch_binds_each_paper_by_returned_id(self):
        rows = [
            paper('1', title='A Study of Logic Programming Semantics',
                  doi=''),
            paper('2', title='Another Study of Logic Programming Semantics',
                  doi=''),
            paper('3', title='A Third Study of Logic Programming Semantics',
                  doi=''),
        ]
        abstracts = {row['id']: f'{LONG_ABSTRACT} Variant {row["id"]}.'
                     for row in rows}
        works = {row['id']: openalex_work(f'W{row["id"]}', row['title'],
                                          row['year'], abstracts[row['id']])
                 for row in rows}
        identities = {row['id']: f'W{row["id"]}' for row in rows}
        titles = {row['id']: row['title'] for row in rows}

        def handler(method, url, body, headers):
            self.assertIn('filter=ids.openalex:', url)
            for field in ('topics', 'keywords', 'referenced_works',
                          'abstract_inverted_index'):
                self.assertIn(field, url)
            return response(openalex_page([
                works['3'], works['1'],
                openalex_work('W999', 'An Unrequested Paper About Semantics',
                              rows[0]['year'], f'{LONG_ABSTRACT} Unbound.'),
                works['1'],
            ]))

        transport = ScriptedTransport(handler)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            refs = Path(tmp) / 'references.json'
            write_references(refs, identities, titles)
            summary = self._run(
                audit_document(rows), transport, out, limit=1,
                provider='openalex', openalex_route='work-id',
                references_path=str(refs))
            self.assertEqual(len(transport.calls), 1)
            self.assertEqual(summary['accepted_count'], 2)
            unit_path = next((out / 'responses').glob('*.json'))
            unit = json.loads(unit_path.read_text(encoding='utf-8'))
            self.assertIn('topics', unit['request_fields'])
            self.assertIn('keywords', unit['request_fields'])
            self.assertIn('referenced_works', unit['request_fields'])
            raw_work = unit['body']['results'][0]
            self.assertIn('topics', raw_work)
            self.assertIn('keywords', raw_work)
            self.assertIn('referenced_works', raw_work)
            self.assertIn('abstract_inverted_index', raw_work)
            per_paper = {entry['id']: entry for entry in summary['per_paper']}
            self.assertEqual(per_paper['2']['status'], 'rejected')
            self.assertIn('requested-work-id-not-returned',
                          per_paper['2']['reason'])
            for paper_id in ('1', '3'):
                record = json.loads(
                    (out / 'accepted' / f'{paper_id}.json')
                    .read_text(encoding='utf-8'))
                self.assertEqual(
                    record['identity']['candidate']['work_id'],
                    f'W{paper_id}')
                self.assertEqual(record['abstract']['text'],
                                 abstracts[paper_id])
                self.assertIn(
                    'work-id-lookup-requires-exact-returned-work-id',
                    record['identity']['strict_rules'])
                self.assertNotIn('topics', record['identity']['candidate'])
                provenance = record['source']['query_meta']
                self.assertEqual(
                    provenance['references']['sha256'],
                    hashlib.sha256(refs.read_bytes()).hexdigest())
            binding = summary['run']['work_id_bindings'][0]
            self.assertEqual(binding['requested_ids'], ['W1', 'W2', 'W3'])
            self.assertEqual(binding['returned_ids'], ['W1', 'W3'])
            self.assertEqual(binding['missing_ids'], ['W2'])
            self.assertEqual(binding['unbound_returned_ids'], ['W999'])
            self.assertEqual(binding['conflicting_duplicate_ids'], [])
            self.assertEqual(
                summary['inputs']['openalex_references']['sha256'],
                hashlib.sha256(refs.read_bytes()).hexdigest())
            self.assertEqual(
                summary['inputs']['openalex_references']['hint_status_counts'],
                {'valid': 3})
            self.assertIn('topics',
                          summary['policy']['openalex_work_id_select_fields'])
            self.assertIn('referenced_works',
                          summary['policy']['openalex_work_id_select_fields'])

    def test_work_id_conflicting_duplicates_are_rejected(self):
        row = paper('1', title='A Study of Logic Programming Semantics',
                    doi='')
        refs = {'1': 'W1'}
        titles = {'1': row['title']}

        def handler(method, url, body, headers):
            return response(openalex_page([
                openalex_work('W1', row['title'], row['year'], LONG_ABSTRACT),
                openalex_work('W1', 'Another Paper About Semantics',
                              row['year'], f'{LONG_ABSTRACT} Other.'),
            ]))

        transport = ScriptedTransport(handler)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            refs_path = Path(tmp) / 'references.json'
            write_references(refs_path, refs, titles)
            summary = self._run(
                audit_document([row]), transport, out, limit=1,
                provider='openalex', openalex_route='work-id',
                references_path=str(refs_path))
            self.assertEqual(summary['accepted_count'], 0)
            self.assertEqual(summary['per_paper'][0]['status'], 'rejected')
            self.assertIn('duplicate-work-id-conflict',
                          summary['per_paper'][0]['reason'])
            binding = summary['run']['work_id_bindings'][0]
            self.assertEqual(binding['conflicting_duplicate_ids'], ['W1'])
            self.assertEqual(binding['returned_ids'], [])
            self.assertFalse((out / 'accepted' / '1.json').exists())

    def test_merged_work_id_never_attaches_to_requested_paper(self):
        row = paper('1', title='A Study of Logic Programming Semantics',
                    doi='')
        refs = {'1': 'W1'}
        titles = {'1': row['title']}
        merged = openalex_work('W2', row['title'], row['year'], LONG_ABSTRACT)

        transport = ScriptedTransport(
            lambda *args: response(openalex_page([merged])))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            refs_path = Path(tmp) / 'references.json'
            write_references(refs_path, refs, titles)
            summary = self._run(
                audit_document([row]), transport, out, limit=1,
                provider='openalex', openalex_route='work-id',
                references_path=str(refs_path))
            self.assertEqual(summary['accepted_count'], 0)
            self.assertIn('requested-work-id-not-returned',
                          summary['per_paper'][0]['reason'])
            binding = summary['run']['work_id_bindings'][0]
            self.assertEqual(binding['unbound_returned_ids'], ['W2'])
            self.assertEqual(binding['missing_ids'], ['W1'])
            self.assertFalse((out / 'accepted' / '1.json').exists())

    def test_stale_cached_title_is_not_queried(self):
        row = paper('1', title='A Study of Logic Programming Semantics',
                    doi='')
        refs = {'1': 'W1'}
        titles = {'1': 'An Entirely Different Cached Title About Nothing'}
        transport = ScriptedTransport(
            lambda *args: (_ for _ in ()).throw(
                AssertionError('a stale hint must not be queried')))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            refs_path = Path(tmp) / 'references.json'
            write_references(refs_path, refs, titles)
            summary = self._run(
                audit_document([row]), transport, out, limit=2,
                provider='openalex', openalex_route='work-id',
                references_path=str(refs_path))
            self.assertEqual(transport.calls, [])
            self.assertEqual(summary['accepted_count'], 0)
            self.assertEqual(summary['pending_remaining_count'], 1)
            self.assertEqual(
                summary['per_paper'][0]['reason'],
                'not-attempted:work-id-hint:stale-query-title')
            self.assertEqual(
                summary['per_paper'][0]['work_id_hint']['status'],
                'stale-query-title')
            self.assertEqual(
                summary['inputs']['openalex_references']['hint_status_counts'],
                {'stale-query-title': 1})

    def test_changed_cache_marks_old_unit_stale_and_queries_new_hint(self):
        row = paper('1', title='A Study of Logic Programming Semantics',
                    doi='')
        stale_work = openalex_work('W1', row['title'], row['year'] + 2,
                                   LONG_ABSTRACT)
        fresh_work = openalex_work('W2', row['title'], row['year'],
                                   LONG_ABSTRACT)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            refs_path = Path(tmp) / 'references.json'
            write_references(refs_path, {'1': 'W1'}, {'1': row['title']})
            first = self._run(
                audit_document([row]),
                ScriptedTransport(lambda *args: response(
                    openalex_page([stale_work]))),
                out, limit=1, provider='openalex',
                openalex_route='work-id', references_path=str(refs_path))
            self.assertEqual(first['accepted_count'], 0)
            self.assertEqual(first['run']['requests_attempted'], 1)

            write_references(refs_path, {'1': 'W2'}, {'1': row['title']})
            fresh_transport = ScriptedTransport(
                lambda *args: response(openalex_page([fresh_work])))
            second = self._run(
                audit_document([row]), fresh_transport, out, limit=1,
                provider='openalex', openalex_route='work-id',
                references_path=str(refs_path))
            self.assertEqual(len(fresh_transport.calls), 1)
            self.assertIn('W2', fresh_transport.calls[0]['url'])
            self.assertEqual(second['run']['requests_attempted'], 1)
            self.assertEqual(second['run']['requests_reused'], 1)
            self.assertEqual(second['accepted_count'], 1)
            outcomes = [attempt['outcome']
                        for attempt in second['per_paper'][0]['attempts']]
            self.assertIn('stale-unit-metadata-mismatch', outcomes)
            record = json.loads(
                (out / 'accepted' / '1.json').read_text(encoding='utf-8'))
            self.assertEqual(record['identity']['candidate']['work_id'], 'W2')

    def test_work_id_stop_is_not_retried_on_resume(self):
        row = paper('1', title='A Study of Logic Programming Semantics',
                    doi='')
        limited = ScriptedTransport(
            lambda *args: response({'error': 'quota exceeded'}, status=429))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            refs_path = Path(tmp) / 'references.json'
            write_references(refs_path, {'1': 'W1'}, {'1': row['title']})
            first = self._run(
                audit_document([row]), limited, out, limit=2,
                provider='openalex', openalex_route='work-id',
                references_path=str(refs_path))
            self.assertEqual(len(limited.calls), 1)
            self.assertEqual(first['run']['stop_reason'],
                             'http-429-rate-limit')

            blocked = ScriptedTransport(
                lambda *args: (_ for _ in ()).throw(
                    AssertionError('a recorded stop must not be retried')))
            second = self._run(
                audit_document([row]), blocked, out, limit=2,
                provider='openalex', openalex_route='work-id',
                references_path=str(refs_path),
                resume_after_stop=True)
            self.assertEqual(blocked.calls, [])
            self.assertEqual(second['run']['requests_attempted'], 0)
            self.assertEqual(second['run']['requests_reused'], 1)
            self.assertEqual(second['accepted_count'], 0)

    def test_openalex_no_doi_identity_survives_cross_provider_hash(self):
        row = paper('1', title='A Study of Logic Programming Semantics',
                    doi='https://www.semanticscholar.org/paper/'
                        + 'a' * 40)

        def handler(method, url, body, headers):
            self.assertIn('filter=title.search:', url)
            return response(openalex_page([
                openalex_work('W1', row['title'], row['year'],
                              LONG_ABSTRACT)]))

        transport = ScriptedTransport(handler)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]), transport, out,
                                limit=1, provider='openalex',
                                openalex_route='title')
            self.assertEqual(summary['accepted_count'], 1)
            record = json.loads(
                (out / 'accepted' / '1.json').read_text(encoding='utf-8'))
            self.assertIsNone(record['identity']['candidate']['doi'])
            self.assertEqual(record['source']['lookup_kind'],
                             'openalex-title-year')
            self.assertFalse(any(
                rule.startswith('work-id')
                for rule in record['identity']['strict_rules']))

    def test_openalex_year_mismatch_still_rejects_hash_doi_record(self):
        row = paper('1', title='A Study of Logic Programming Semantics',
                    doi='https://www.semanticscholar.org/paper/'
                        + 'b' * 40)
        transport = ScriptedTransport(lambda *args: response(openalex_page([
            openalex_work('W1', row['title'], row['year'] + 2,
                          LONG_ABSTRACT)])))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]), transport, out,
                                limit=1, provider='openalex',
                                openalex_route='title')
            self.assertEqual(summary['accepted_count'], 0)
            self.assertIn('identity-rejected:year-mismatch',
                          summary['per_paper'][0]['reason'])

    def test_s2_requested_hash_mismatch_is_still_rejected(self):
        row = paper(doi='https://www.semanticscholar.org/paper/'
                        + 'c' * 40)
        payload = [{
            'paperId': 'd' * 40,
            'title': row['title'],
            'abstract': LONG_ABSTRACT,
            'year': row['year'],
            'venue': 'International Conference on Logic Programming',
            'authors': [{'name': 'Alice Smith'}],
            'externalIds': {},
        }]
        transport = ScriptedTransport(lambda *args: response(payload))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            summary = self._run(audit_document([row]), transport, out,
                                limit=1, provider='semantic-scholar')
            self.assertEqual(summary['accepted_count'], 0)
            self.assertIn('identity-rejected:paperhash-conflict',
                          summary['per_paper'][0]['reason'])

    def test_work_id_source_doi_mismatch_is_rejected(self):
        row = paper('1', title='A Study of Logic Programming Semantics',
                    doi='10.1000/xyz')
        transport = ScriptedTransport(lambda *args: response(openalex_page([
            openalex_work('W1', row['title'], row['year'], LONG_ABSTRACT,
                          doi='https://doi.org/10.1000/different')])))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'acquisition'
            refs_path = Path(tmp) / 'references.json'
            write_references(refs_path, {'1': 'W1'}, {'1': row['title']})
            summary = self._run(
                audit_document([row]), transport, out, limit=1,
                provider='openalex', openalex_route='work-id',
                references_path=str(refs_path))
            self.assertEqual(summary['accepted_count'], 0)
            self.assertIn('identity-rejected:doi-conflict',
                          summary['per_paper'][0]['reason'])

    def test_work_id_spec_caps_batch_and_binds_request_identity(self):
        config = acquire.protocol_defaults()
        papers = [{**paper(str(index)), '_openalex_work_id': f'W{index}'}
                  for index in range(101)]
        with self.assertRaises(acquire.AcquisitionError):
            acquire.build_openalex_work_id_spec(papers, config)
        spec = acquire.build_openalex_work_id_spec(papers[:100], config)
        self.assertEqual(len(spec.lookups), 100)
        self.assertEqual(len(spec.query_meta['work_ids']), 100)
        self.assertIn('abstract_inverted_index', spec.fields)
        for field in ('topics', 'keywords', 'referenced_works'):
            self.assertIn(field, spec.fields)

        first = acquire.build_openalex_work_id_spec(
            [{**paper('1'), '_openalex_work_id': 'W1'}], config)
        second = acquire.build_openalex_work_id_spec(
            [{**paper('2'), '_openalex_work_id': 'W1'}], config)
        self.assertEqual(first.url, second.url)
        self.assertNotEqual(acquire._request_id(first),
                            acquire._request_id(second))

    def test_references_cache_rejects_invalid_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'references.json'
            write_references(path, {'1': 'not-a-work-id'}, {'1': 'Title'})
            with self.assertRaises(acquire.AcquisitionError):
                acquire.load_references_cache(path)

    def test_label_fields_are_rejected(self):
        row = paper()
        row['Label'] = 3
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'audit.json'
            path.write_text(json.dumps(audit_document([row])), encoding='utf-8')
            with self.assertRaises(acquire.AcquisitionError):
                acquire.load_audit(path)


if __name__ == '__main__':
    unittest.main()
