"""Focused tests for label-blind metadata recovery gates.

These tests exercise the recovery decision surface directly.  They never touch
the network, the frozen snapshot, the datasets or researcher ratings.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

from reading_priority import data
from reading_priority.abstract_enrichment.config import load_config

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'goal_metadata_recovery', ROOT / 'scripts/goal_metadata_recovery.py')
RECOVERY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RECOVERY
SPEC.loader.exec_module(RECOVERY)

CONFIG, _ = load_config(ROOT / 'experiments/abstracts.json')


def abstract_index(text):
    index = {}
    for position, token in enumerate(text.split()):
        index.setdefault(token, []).append(position)
    return index


def abstract_text(prefix='alpha', tokens=40):
    return ' '.join(f'{prefix}{number}' for number in range(tokens))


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


def work(work_id='W1', **overrides):
    value = {
        'id': f'https://openalex.org/{work_id}',
        'doi': 'https://doi.org/10.1000/xyz',
        'display_name': 'A Study of Logic Programming Semantics',
        'publication_year': 2021,
        'authorships': [
            {'author': {'display_name': 'Alice Smith'}},
            {'author': {'display_name': 'Bob Jones'}},
        ],
        'primary_location': {
            'source': {
                'display_name': 'International Conference on Logic Programming',
                'type': 'conference',
            },
        },
        'type': 'article',
        'created_date': '2021-01-01',
        'updated_date': '2021-01-02',
    }
    value.update(overrides)
    return value


def source_unit(works, route='doi', truncated=False, count=None,
                query_key='q1'):
    body = {'results': works}
    body_text = json.dumps(body)
    unit = {
        'kind': 'openalex-response-unit',
        'schema_version': 1,
        'query_key': query_key,
        'status': 200,
        'body_text': body_text,
        'body_sha256': hashlib.sha256(body_text.encode()).hexdigest(),
        'checksum': 'a' * 64,
        'retrieved_utc': '2026-01-01T00:00:00+00:00',
        'query': {
            'route': route,
            'url': 'https://api.openalex.org/works/doi:10.1000/xyz',
            'semantic': {'endpoint': 'test'},
        },
        'count': len(works) if count is None else count,
        'truncated': truncated,
    }
    return RECOVERY.SourceUnit(
        'test-source', 'test-response', Path('unit.json'), 'b' * 64, unit,
        'CC0 for OpenAlex metadata', 'https://openalex.org/')


def candidate(record):
    return RECOVERY.CandidateRecord(
        RECOVERY.candidate_from_work(record), record, source_unit([record]))


class RecoveryDecisionTests(unittest.TestCase):
    def test_exact_closed_doi_response_recovers_usable_text(self):
        text = abstract_text()
        record = work(abstract_inverted_index=abstract_index(text))
        outcome = RECOVERY.recover_from_candidates(
            paper(), [candidate(record)], CONFIG)
        self.assertEqual(outcome['status'], 'recovered')
        self.assertEqual(outcome['reconstruction']['abstract_text'], text)
        self.assertEqual(outcome['confidence_class'], 'confirmed-doi-title-year')

    def test_identity_collision_is_ambiguous_and_recovers_nothing(self):
        first = work(
            work_id='W1', doi='https://doi.org/10.1000/xyz',
            abstract_inverted_index=abstract_index(abstract_text('first')))
        second = work(
            work_id='W2', doi=None,
            abstract_inverted_index=abstract_index(abstract_text('second')))
        unit = source_unit([first, second], route='title-year', count=2)
        candidates = [
            RECOVERY.CandidateRecord(
                RECOVERY.candidate_from_work(record), record, unit)
            for record in (first, second)
        ]
        outcome = RECOVERY.recover_from_candidates(paper(), candidates, CONFIG)
        self.assertEqual(outcome['status'], 'not_recovered')
        self.assertEqual(outcome['reason'], 'ambiguous-multiple-eligible-candidates')
        self.assertIsNone(outcome['record'])

    def test_mismatched_title_never_falls_back_to_doi(self):
        record = work(
            display_name='A Completely Different Article',
            abstract_inverted_index=abstract_index(abstract_text()))
        outcome = RECOVERY.recover_from_candidates(
            paper(), [candidate(record)], CONFIG)
        self.assertEqual(outcome['status'], 'not_recovered')
        self.assertEqual(outcome['reason'],
                         'no-candidate-satisfies-acceptance-rules')

    def test_truncated_search_blocks_uniqueness(self):
        text = abstract_text()
        record = work(abstract_inverted_index=abstract_index(text))
        unit = source_unit([record], route='title-year', truncated=True, count=20)
        candidates = [RECOVERY.CandidateRecord(
            RECOVERY.candidate_from_work(record), record, unit)]
        outcome = RECOVERY.recover_from_candidates(paper(), candidates, CONFIG)
        self.assertEqual(outcome['status'], 'not_recovered')
        self.assertEqual(outcome['reason'], 'truncated-search-blocks-uniqueness')

    def test_provider_placeholder_is_rejected(self):
        text = 'abstract not available ' + abstract_text()
        record = work(abstract_inverted_index=abstract_index(text))
        outcome = RECOVERY.recover_from_candidates(
            paper(), [candidate(record)], CONFIG)
        self.assertEqual(outcome['status'], 'rejected')
        self.assertIn('placeholder', outcome['reason'])
        self.assertIsNone(outcome['record'])

    def test_short_and_malformed_abstracts_are_rejected(self):
        short = work(abstract_inverted_index=abstract_index('too short text'))
        short_outcome = RECOVERY.recover_from_candidates(
            paper(), [candidate(short)], CONFIG)
        self.assertEqual(short_outcome['status'], 'rejected')
        self.assertIn('too_short', short_outcome['reason'])
        malformed = work(abstract_inverted_index={'alpha': [0], 'beta': [2]})
        malformed_outcome = RECOVERY.recover_from_candidates(
            paper(), [candidate(malformed)], CONFIG)
        self.assertEqual(malformed_outcome['status'], 'rejected')
        self.assertIn('gapped-positions', malformed_outcome['reason'])

    def test_title_copy_is_rejected(self):
        title = ' '.join(f'word{number}' for number in range(30))
        record = work(display_name=title,
                      abstract_inverted_index=abstract_index(title))
        outcome = RECOVERY.recover_from_candidates(
            paper(title=title), [candidate(record)], CONFIG)
        self.assertEqual(outcome['status'], 'rejected')
        self.assertIn('title_copy', outcome['reason'])


class CorpusInvariantTests(unittest.TestCase):
    def test_usable_baseline_rows_are_never_reprocessed(self):
        metadata = data.Paper('1', 'A Study of Logic Programming Semantics',
                              'iclp', 2021, 'Alice Smith', '10.1000/xyz')
        record = {
            'id': '1', 'dataset': 'train', 'title': metadata.title,
            'venue': metadata.venue, 'year': metadata.year,
            'authors': metadata.authors, 'doi': metadata.doi,
            'usable_abstract': True, 'abstract_text': 'baseline text',
            'abstract_sha256': hashlib.sha256(b'baseline text').hexdigest(),
            'match_status': 'confirmed', 'content_status': 'usable',
            'raw_content_status': 'usable', 'quarantine': None,
        }
        abstracts, decisions, _ = RECOVERY.recover_all(
            [record], {'1': ('train', metadata)}, [], CONFIG)
        self.assertEqual(abstracts, {})
        self.assertEqual(decisions, {})

    def test_reused_text_across_different_titles_is_rejected(self):
        abstracts = {
            '1': {'id': '1', 'title': 'First Title',
                  'abstract_sha256': 'a' * 64},
            '2': {'id': '2', 'title': 'Second Title',
                  'abstract_sha256': 'a' * 64},
        }
        decisions = {
            '1': {'status': 'recovered', 'reason': 'recovered'},
            '2': {'status': 'recovered', 'reason': 'recovered'},
        }
        RECOVERY._apply_reuse_guard(abstracts, decisions, {})
        self.assertEqual(abstracts, {})
        for decision in decisions.values():
            self.assertEqual(decision['status'], 'rejected')
            self.assertEqual(decision['reason'],
                             'reused-abstract-text-across-different-titles')

    def test_pending_priority_separates_unqueried_from_exhausted_sources(self):
        rows = [
            {'id': 'a', 'prior_state': 'unqueried'},
            {'id': 'b', 'prior_state': 'source_has_no_abstract'},
            {'id': 'c', 'prior_state': 'source_placeholder'},
        ]
        priority = RECOVERY._pending_priority(rows)
        self.assertEqual(priority['unqueried'], ['a'])
        self.assertEqual(priority['source_exhausted'], ['b'])
        self.assertEqual(priority['source_rejected_text'], ['c'])


if __name__ == '__main__':
    unittest.main()
