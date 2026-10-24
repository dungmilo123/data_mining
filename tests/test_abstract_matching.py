import unittest

from reading_priority.abstract_enrichment.config import load_config
from reading_priority.abstract_enrichment.matching import (
    build_query_plan, candidate_from_work, escape_search_literal,
    evaluate_candidates, normalize_doi, plan_routes)


def paper(**overrides):
    value = {
        'id': '1',
        'title': 'A Study of Logic Programming Semantics',
        'venue': 'iclp',
        'year': 2021,
        'authors': 'Alice Smith, Bob Jones',
        'doi': '10.1000/xyz',
    }
    value.update(overrides)
    return value


def work(**overrides):
    value = {
        'id': 'https://openalex.org/W100',
        'doi': 'https://doi.org/10.1000/xyz',
        'display_name': 'A Study of Logic Programming Semantics',
        'publication_year': 2021,
        'authorships': [
            {'author': {'display_name': 'Alice Smith'}},
            {'author': {'display_name': 'Bob Jones'}},
        ],
        'primary_location': {
            'source': {'display_name':
                       'International Conference on Logic Programming',
                       'type': 'conference'}},
        'type': 'article',
        'abstract_inverted_index': {'hello': [0]},
    }
    value.update(overrides)
    return value


def agent(value):
    return candidate_from_work(value)


class DoiTests(unittest.TestCase):
    def test_plain_resolver_and_prefix_forms_normalize(self):
        expected = '10.1000/xyz'
        for raw in ('10.1000/XYZ', 'https://doi.org/10.1000/XYZ',
                    'http://dx.doi.org/10.1000/XYZ', 'doi: 10.1000/XYZ',
                    '<10.1000/XYZ>'):
            result = normalize_doi(raw)
            self.assertTrue(result['valid'], raw)
            self.assertEqual(result['normalized'], expected)

    def test_arbitrary_urls_and_malformed_values_are_invalid(self):
        for raw in (
                'https://www.semanticscholar.org/paper/abc',
                'https://example.org/10.1000/xyz',
                '10.12/too-short-registrant',
                'not-a-doi',
                '',
                '10.1000/has space'):
            result = normalize_doi(raw)
            self.assertFalse(result['valid'], raw)
            self.assertIsNotNone(result['reason'])

    def test_repeated_doi_remains_a_hint_not_identity(self):
        first = paper(id='1')
        second = paper(id='2', title='A Completely Different Article')
        self.assertEqual(normalize_doi(first['doi'])['normalized'],
                         normalize_doi(second['doi'])['normalized'])
        decision_one = evaluate_candidates(
            first, [agent(work())], [{'route': 'doi', 'status': 'ok',
                                      'truncated': False, 'count': 1}],
            load_config('experiments/abstracts.json')[0])
        decision_two = evaluate_candidates(
            second, [agent(work())], [{'route': 'doi', 'status': 'ok',
                                       'truncated': False, 'count': 1}],
            load_config('experiments/abstracts.json')[0])
        self.assertEqual(decision_one['match_status'], 'confirmed')
        self.assertNotEqual(decision_two['match_status'], 'confirmed')


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.config, _ = load_config('experiments/abstracts.json')

    def test_three_routes_and_invalid_doi_never_queried(self):
        routes = plan_routes(paper(doi='https://example.org/not-a-doi'),
                             self.config)
        self.assertEqual([item['route'] for item in routes],
                         ['doi', 'title-year', 'title'])
        self.assertIsNone(routes[0]['query'])
        self.assertEqual(routes[0]['doi_invalid_reason'], 'non-doi-url')
        self.assertIsNotNone(routes[1]['query'])
        self.assertIsNotNone(routes[2]['query'])

    def test_search_literals_are_escaped_and_never_become_operators(self):
        literal = 'Logic, Money & "Quotes": a|b'
        escaped = escape_search_literal(literal)
        self.assertNotIn(',', escaped)
        self.assertNotIn('&', escaped)
        self.assertNotIn('|', escaped)
        self.assertNotIn('"', escaped)
        self.assertIn('%252C', escaped)
        routes = plan_routes(paper(title=literal), self.config)
        for route in routes[1:]:
            url = route['query']['url']
            self.assertTrue(url.startswith('https://api.openalex.org/works?'))
            self.assertIn('title.search:', url)
            self.assertNotIn('&filter=', url)
            self.assertNotIn('publication_year=2021', url)

    def test_affected_comma_title_uses_the_api_edge_safe_encoding(self):
        title = ('Proceedings 41st International Conference on Logic '
                 'Programming, ICLP 2025, Rende, Italy, 12-19th September 2025.')
        escaped = escape_search_literal(title)
        self.assertIn('%252C', escaped)
        self.assertNotIn(',', escaped)
        routes = plan_routes(paper(title=title, year=2026), self.config)
        url = routes[1]['query']['url']
        self.assertIn('title.search:', url)
        self.assertIn('%252C', url)
        self.assertIn(',publication_year:2026', url)
        # The pre-fix single encoding is exactly what the API edge rejected.
        self.assertNotIn('title.search:' + escaped.replace('%252C', '%2C'), url)
        question = 'Which tool to use? Grounded reasoning in everyday environments'
        question_escaped = escape_search_literal(question)
        self.assertIn('%253F', question_escaped)
        self.assertNotIn('?', question_escaped)

    def test_query_plan_deduplicates_shared_dois_but_keeps_papers(self):
        manifest = {
            'papers': [
                {**paper(id='1'), 'dataset': 'train',
                 'metadata_fingerprint': 'a' * 64},
                {**paper(id='2'), 'dataset': 'train',
                 'metadata_fingerprint': 'b' * 64},
            ]
        }
        plan = build_query_plan(manifest, self.config)
        doi_queries = [query for query in plan['queries'].values()
                       if query['route'] == 'doi']
        self.assertEqual(len(doi_queries), 1)
        self.assertEqual(doi_queries[0]['paper_ids'], ['1', '2'])
        self.assertEqual(len(plan['papers']), 2)


class MatchingPolicyTests(unittest.TestCase):
    def setUp(self):
        self.config, _ = load_config('experiments/abstracts.json')
        self.evidence = [{'route': 'doi', 'status': 'ok',
                          'truncated': False, 'count': 1}]

    def decide(self, paper_value, works, evidence=None):
        return evaluate_candidates(
            paper_value, [agent(item) for item in works],
            evidence or self.evidence, self.config)

    def test_exact_doi_title_year_is_confirmed(self):
        decision = self.decide(paper(), [work()])
        self.assertEqual(decision['match_status'], 'confirmed')
        self.assertEqual(decision['confidence_class'],
                         'confirmed-doi-title-year')
        self.assertEqual(decision['accepted_work_id'], 'W100')

    def test_venue_or_author_context_confirms_without_doi(self):
        decision = self.decide(
            paper(doi=''),
            [work(doi=None, authorships=[])],
            [{'route': 'title-year', 'status': 'ok', 'truncated': False,
              'count': 1}])
        self.assertEqual(decision['match_status'], 'confirmed')
        self.assertEqual(decision['confidence_class'],
                         'confirmed-title-year-context')

    def test_one_year_offset_requires_both_corroborations(self):
        decision = self.decide(
            paper(doi=''),
            [work(doi=None, publication_year=2022)],
            [{'route': 'title-year', 'status': 'ok', 'truncated': False,
              'count': 1}])
        self.assertEqual(decision['match_status'], 'confirmed')
        self.assertEqual(decision['confidence_class'],
                         'confirmed-title-year-offset')
        missing_authors = self.decide(
            paper(doi='', authors=''),
            [work(doi=None, publication_year=2022, authorships=[])],
            [{'route': 'title-year', 'status': 'ok', 'truncated': False,
              'count': 1}])
        self.assertEqual(missing_authors['match_status'], 'candidate-only')

    def test_short_or_generic_title_needs_both_corroborations(self):
        short = paper(title='Logic', authors='Alice Smith')
        decision = self.decide(
            short, [work(doi=None, display_name='Logic', primary_location={})],
            [{'route': 'title-year', 'status': 'ok', 'truncated': False,
              'count': 1}])
        self.assertEqual(decision['match_status'], 'candidate-only')
        self.assertEqual(decision['failure_reason'],
                         'no-candidate-satisfies-acceptance-rules')

    def test_missing_context_is_not_agreement(self):
        decision = self.decide(
            paper(doi='', authors=''),
            [work(doi=None, authorships=[], primary_location={})],
            [{'route': 'title-year', 'status': 'ok', 'truncated': False,
              'count': 1}])
        self.assertEqual(decision['match_status'], 'candidate-only')

    def test_venue_and_author_contradictions_prevent_confirmation(self):
        venue_conflict = self.decide(
            paper(doi='', venue='cav'),
            [work(doi=None, primary_location={
                'source': {'display_name': 'Logic in Computer Science'}})],
            [{'route': 'title-year', 'status': 'ok', 'truncated': False,
              'count': 1}])
        self.assertEqual(venue_conflict['match_status'], 'candidate-only')
        author_conflict = self.decide(
            paper(doi='', authors='Carol White'),
            [work(doi=None, primary_location={})],
            [{'route': 'title-year', 'status': 'ok', 'truncated': False,
              'count': 1}])
        self.assertEqual(author_conflict['match_status'], 'candidate-only')

    def test_competing_eligible_candidates_are_ambiguous(self):
        second = work(id='https://openalex.org/W200')
        decision = self.decide(paper(), [work(), second])
        self.assertEqual(decision['match_status'], 'ambiguous')
        self.assertEqual(decision['competing_work_ids'], ['W100', 'W200'])

    def test_truncated_search_blocks_automatic_acceptance(self):
        decision = self.decide(
            paper(doi=''),
            [work(doi=None)],
            [{'route': 'title-year', 'status': 'ok', 'truncated': True,
              'count': 250}])
        self.assertEqual(decision['match_status'], 'candidate-only')
        self.assertEqual(decision['failure_reason'],
                         'truncated-search-blocks-uniqueness')

    def test_wrong_doi_evidence_is_retained_but_never_wins(self):
        wrong = work(id='https://openalex.org/W300',
                     doi='https://doi.org/10.1000/wrong',
                     display_name='A Different Article')
        decision = self.decide(paper(), [work(), wrong])
        self.assertEqual(decision['match_status'], 'confirmed')
        self.assertIn('W300', decision['conflicts']['doi_mismatch'])

    def test_candidate_without_title_match_is_not_accepted(self):
        decision = self.decide(
            paper(),
            [work(display_name='Unrelated Work', doi='https://doi.org/10.1000/wrong')])
        self.assertEqual(decision['match_status'], 'candidate-only')


if __name__ == '__main__':
    unittest.main()
