import json
import unittest

from reading_priority.abstract_enrichment.config import load_config
from reading_priority.abstract_enrichment.matching import build_query, plan_routes
from reading_priority.abstract_enrichment.sources import (
    HttpResponse, OpenAlexAdapter, TransportError, extract_works)


class CapturingTransport:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def get(self, url, headers, timeout):
        self.calls.append({'url': url, 'headers': dict(headers),
                           'timeout': timeout})
        if self.error is not None:
            raise self.error
        return self.response


def paper():
    return {'id': '1', 'title': 'A Study of Logic Programming Semantics',
            'venue': 'iclp', 'year': 2021,
            'authors': 'Alice Smith', 'doi': '10.1000/xyz'}


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.config, _ = load_config('experiments/abstracts.json')
        self.routes = plan_routes(paper(), self.config)
        self.doi_query = self.routes[0]['query']
        self.title_query = self.routes[1]['query']

    def test_documented_endpoints_and_fields(self):
        self.assertEqual(self.doi_query['url'],
                         'https://api.openalex.org/works/doi:10.1000/xyz')
        self.assertIn('filter=title.search:', self.title_query['url'])
        self.assertIn('publication_year:2021', self.title_query['url'])
        self.assertIn('abstract_inverted_index', self.title_query['url'])
        self.assertIn('per-page=20', self.title_query['url'])

    def test_non_allowlisted_hosts_are_refused_without_a_call(self):
        adapter = OpenAlexAdapter(
            self.config, transport=CapturingTransport(
                HttpResponse(200, {}, b'{}')),
            environ={})
        with self.assertRaises(TransportError):
            adapter.fetch({'url': 'https://example.org/works',
                           'route': 'doi', 'query_key': 'x',
                           'route_index': 0, 'semantic': {}})

    def test_bearer_key_stays_out_of_urls_and_body(self):
        secret = 'super-secret-key'
        transport = CapturingTransport(HttpResponse(
            200, {'content-type': 'application/json'},
            b'{"meta": {"count": 1}, "results": []}'))
        adapter = OpenAlexAdapter(self.config, transport=transport,
                                  environ={'OPENALEX_API_KEY': secret})
        response = adapter.fetch(self.doi_query)
        self.assertEqual(adapter.access_mode, 'api-key')
        self.assertEqual(transport.calls[0]['headers']['Authorization'],
                         f'Bearer {secret}')
        self.assertNotIn(secret, self.doi_query['url'])
        self.assertNotIn(secret, json.dumps(self.doi_query['semantic']))
        self.assertNotIn(secret, response.body_text)
        self.assertEqual(response.status, 200)

    def test_echoed_secret_is_redacted_and_marked(self):
        secret = 'echoed-secret'
        body = json.dumps({'meta': {'count': 0}, 'results': [],
                           'echo': secret}).encode()
        adapter = OpenAlexAdapter(
            self.config, transport=CapturingTransport(HttpResponse(
                200, {}, body)), environ={'OPENALEX_API_KEY': secret})
        response = adapter.fetch(self.doi_query)
        self.assertTrue(response.redacted)
        self.assertNotIn(secret, response.body_text)
        self.assertIn('[REDACTED]', response.body_text)
        self.assertNotEqual(response.source_body_sha256, response.body_sha256)

    def test_transport_error_is_sanitized(self):
        secret = 'error-secret'
        adapter = OpenAlexAdapter(
            self.config, transport=CapturingTransport(
                error=TransportError(f'failed with {secret}')),
            environ={'OPENALEX_API_KEY': secret})
        with self.assertRaises(TransportError) as caught:
            adapter.fetch(self.doi_query)
        self.assertNotIn(secret, str(caught.exception))

    def test_anonymous_mode_has_no_authorization_header(self):
        transport = CapturingTransport(HttpResponse(
            200, {}, b'{"meta": {"count": 0}, "results": []}'))
        adapter = OpenAlexAdapter(self.config, transport=transport, environ={})
        adapter.fetch(self.doi_query)
        self.assertEqual(adapter.access_mode, 'anonymous')
        self.assertNotIn('Authorization', transport.calls[0]['headers'])


class WorksTests(unittest.TestCase):
    def test_truncation_and_empty_results_are_explicit(self):
        from reading_priority.abstract_enrichment.sources import ResponseData
        data = ResponseData(
            status=200, headers={}, body_text='{}', body_sha256='a',
            source_body_sha256='a', redacted=False, cost_usd=0.0,
            cost_source='response', retry_after=None, remaining_usd=None,
            reset_seconds=None, meta={'count': 250, 'per_page': 20},
            payload={'meta': {'count': 250, 'per_page': 20}, 'results': []})
        works, meta = extract_works(data)
        self.assertEqual(works, [])
        self.assertTrue(meta['truncated'])
        not_found = ResponseData(
            status=404, headers={}, body_text='{}', body_sha256='a',
            source_body_sha256='a', redacted=False, cost_usd=0.0,
            cost_source='response', retry_after=None, remaining_usd=None,
            reset_seconds=None, meta={}, payload=None)
        works, meta = extract_works(not_found)
        self.assertEqual(works, [])
        self.assertTrue(meta['not_found'])


if __name__ == '__main__':
    unittest.main()
