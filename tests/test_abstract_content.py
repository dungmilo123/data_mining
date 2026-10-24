import unittest

from reading_priority.abstract_enrichment.abstracts import (
    apply_reuse_checks, build_sidecar, fallback_text, reconstruct,
    screen_content, token_count)
from reading_priority.abstract_enrichment.config import load_config


def paper(title='A Study of Logic Programming Semantics'):
    return {
        'id': '1', 'dataset': 'train', 'title': title, 'venue': 'iclp',
        'year': 2021, 'authors': 'Alice Smith', 'doi': '10.1000/xyz',
        'metadata_fingerprint': 'a' * 64,
    }


def sidecar(identity, title, text, work_id='W1', usable=True,
            content_status='usable'):
    import hashlib
    normalized = ' '.join(text.split())
    return {
        'id': identity, 'dataset': 'train', 'title': title,
        'venue': 'iclp', 'year': 2021, 'authors': '',
        'doi': '', 'accepted_work_id': work_id,
        'match_status': 'confirmed', 'confidence_class':
        'confirmed-doi-title-year', 'content_status': content_status,
        'usable_abstract': usable, 'abstract_text': text if usable else None,
        'abstract_sha256': hashlib.sha256(text.encode()).hexdigest(),
        'abstract_whitespace_sha256': hashlib.sha256(
            normalized.encode()).hexdigest(),
        'abstract_token_count': token_count(text),
        'fallback_text': fallback_text(title, usable, text if usable else None),
        'quarantine': None,
    }


class ReconstructTests(unittest.TestCase):
    def setUp(self):
        self.config, _ = load_config('experiments/abstracts.json')

    def test_known_token_positions_reconstruct_exactly(self):
        index = {'The': [0], 'cat': [2, 4], 'sat': [1], 'on': [3]}
        result = reconstruct(index, self.config)
        self.assertEqual(result['status'], 'reconstructed')
        self.assertEqual(result['abstract_text'], 'The sat cat on cat')
        self.assertEqual(result['token_count'], 5)

    def test_malformed_indices_produce_explicit_status(self):
        cases = [
            ({'a': []}, 'invalid-positions'),
            ({'a': [-1]}, 'negative-position'),
            ({'a': [0], 'b': [0]}, 'overlapping-position'),
            ({'a': [0], 'b': [2]}, 'gapped-positions'),
            ({'a': [True]}, 'non-integer-position'),
            ({'a': [0], '': [1]}, 'invalid-token'),
            ({'a': 'not-a-list'}, 'invalid-positions'),
            ({}, 'empty-index'),
            ([], 'index-not-object'),
            (None, 'null-inverted-index'),
        ]
        for index, expected in cases:
            with self.subTest(index=index):
                result = reconstruct(index, self.config)
                self.assertNotEqual(result['status'], 'reconstructed')
                self.assertEqual(result['reason'], expected)
                self.assertIsNone(result['abstract_text'])

    def test_oversized_indices_are_rejected_without_allocation(self):
        index = {f't{index}': [index] for index in range(20001)}
        result = reconstruct(index, self.config)
        self.assertEqual(result['status'], 'invalid_abstract')
        self.assertEqual(result['reason'], 'too-many-tokens')

    def test_generated_substitute_text_is_never_returned(self):
        result = reconstruct({'a': [0], 'b': [2]}, self.config)
        self.assertIsNone(result['abstract_text'])


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.config, _ = load_config('experiments/abstracts.json')

    def test_short_long_placeholder_and_title_copy_are_unusable(self):
        short = screen_content('Title', 'only a few words', self.config)
        self.assertEqual(short['content_status'], 'too_short')
        long = screen_content('Title', ' '.join(['word'] * 5001), self.config)
        self.assertEqual(long['content_status'], 'too_long')
        placeholder = screen_content(
            'Title', 'Abstract not available ' + ' '.join(['word'] * 30),
            self.config)
        self.assertEqual(placeholder['content_status'], 'placeholder')
        title = ' '.join(['title'] * 20)
        title_copy = screen_content(title, title, self.config)
        self.assertEqual(title_copy['content_status'], 'title_copy')

    def test_declared_lengths_are_quality_screens_not_relevance(self):
        text = ' '.join(['token'] * 20)
        self.assertEqual(screen_content('Title', text, self.config)[
            'content_status'], 'usable')
        text = ' '.join(['token'] * 19)
        self.assertEqual(screen_content('Title', text, self.config)[
            'content_status'], 'too_short')

    def test_fallback_is_exact_title_for_every_unusable_state(self):
        title = 'Exact  Original\tTitle with Unicode — ünïcode'
        for usable in (False,):
            self.assertEqual(fallback_text(title, usable, None), title)
        abstract = 'a real abstract with enough tokens to be included'
        self.assertEqual(fallback_text(title, True, abstract),
                         title + '\n\n' + abstract)


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.config, _ = load_config('experiments/abstracts.json')

    def test_same_title_group_reuse_is_diagnostic_only(self):
        text = ' '.join(['shared'] * 40)
        items = [sidecar('1', 'Same Title', text, work_id='W1'),
                 sidecar('2', 'Same Title', text, work_id='W1')]
        apply_reuse_checks(items, self.config)
        self.assertTrue(all(item['usable_abstract'] for item in items))
        self.assertTrue(all(item['quarantine'] is None for item in items))

    def test_cross_title_work_reuse_quarantines_both(self):
        text_a = ' '.join(['alpha'] * 40)
        text_b = ' '.join(['beta'] * 40)
        items = [sidecar('1', 'First Title', text_a, work_id='W1'),
                 sidecar('2', 'Second Title', text_b, work_id='W1')]
        result = apply_reuse_checks(items, self.config)
        self.assertFalse(any(item['usable_abstract'] for item in items))
        for item in items:
            self.assertEqual(item['content_status'], 'quarantined')
            self.assertIn('reused-work-cross-title', item['quarantine']['reasons'])
            self.assertEqual(item['fallback_text'], item['title'])
        self.assertTrue(result['reused_work_groups'])

    def test_exact_duplicate_cross_title_is_quarantined(self):
        text = ' '.join(['shared'] * 40)
        items = [sidecar('1', 'First Title', text, work_id='W1'),
                 sidecar('2', 'Second Title', text, work_id='W2')]
        apply_reuse_checks(items, self.config)
        for item in items:
            self.assertEqual(item['content_status'], 'quarantined')
            self.assertIn('duplicate-abstract-cross-title',
                          item['quarantine']['reasons'])

    def test_near_duplicate_is_quarantined_deterministically(self):
        base = [f'token{index}' for index in range(100)]
        near = base[:-1] + ['different']
        items = [sidecar('1', 'First Title', ' '.join(base), work_id='W1'),
                 sidecar('2', 'Second Title', ' '.join(near), work_id='W2')]
        apply_reuse_checks(items, self.config)
        self.assertFalse(any(item['usable_abstract'] for item in items))
        self.assertIn('near-duplicate-cross-title',
                      items[0]['quarantine']['reasons'])


class SidecarTests(unittest.TestCase):
    def setUp(self):
        self.config, _ = load_config('experiments/abstracts.json')

    def test_unusable_states_return_the_original_title_bytes(self):
        title = 'Original Title — ünïcode'
        for match_status in ('deferred', 'failed', 'no-match',
                             'candidate-only', 'ambiguous'):
            for reason in ('not_attempted', 'no_abstract', 'invalid_abstract',
                           'too_short', 'placeholder', 'title_copy'):
                match = {'match_status': match_status, 'confidence_class': None,
                         'accepted_work_id': None, 'failure_reason': reason,
                         'candidates': [], 'conflicts': {}}
                content = {'content_status': reason, 'reason': reason,
                           'abstract_text': None}
                item = build_sidecar(paper(title), match, content, [],
                                     self.config)
                self.assertFalse(item['usable_abstract'])
                self.assertEqual(item['fallback_text'], title)
                self.assertIsNone(item['abstract_text'])

    def test_confirmed_usable_content_uses_declared_serialization(self):
        text = ' '.join(['token'] * 30)
        match = {'match_status': 'confirmed',
                 'confidence_class': 'confirmed-doi-title-year',
                 'accepted_work_id': 'W1', 'failure_reason': None,
                 'candidates': [], 'conflicts': {}}
        content = {'content_status': 'usable', 'reason': None,
                   'abstract_text': text}
        item = build_sidecar(paper(), match, content, [], self.config)
        self.assertTrue(item['usable_abstract'])
        self.assertEqual(item['fallback_text'], paper()['title'] + '\n\n' + text)
        self.assertEqual(item['fallback_serializer'],
                         'title-or-title-abstract-v1')
        self.assertEqual(item['abstract_sha256'],
                         __import__('hashlib').sha256(text.encode()).hexdigest())


if __name__ == '__main__':
    unittest.main()
