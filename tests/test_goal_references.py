"""Bibliographic vocabulary and content identity stay inside the fitting fold."""
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from reading_priority.goal import features


class ReferenceFeatureTests(unittest.TestCase):
    def test_repeated_held_out_reference_is_not_added_to_vocabulary(self):
        titles = {pid: f'Paper {pid}' for pid in ('a', 'b', 'c', 'd')}
        payload = {'queries': [{'id': pid, 'title': title} for pid, title in titles.items()],
                   'references': {'a': ['W1'], 'b': ['W1'],
                                  'c': ['W9999'], 'd': ['W9999']}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'artifacts/goal3/references.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(payload))
            with patch.object(features, 'ROOT', root):
                fit, held_out = features.reference_block(('a', 'b'), ('c', 'd'), titles)
        np.testing.assert_array_equal((fit @ fit.T).toarray(), np.ones((2, 2)))
        np.testing.assert_array_equal(held_out.toarray(), np.zeros((2, 1)))

    def test_stale_same_id_title_is_rejected(self):
        payload = {'queries': [{'id': 'a', 'title': 'An unrelated paper'}],
                   'references': {'a': ['W1']}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'artifacts/goal3/references.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(payload))
            with patch.object(features, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, 'stale reference metadata'):
                    features.reference_block(('a',), (), {'a': 'Correct paper title'})


class OpenAlexAboutnessFeatureTests(unittest.TestCase):
    def test_unseen_held_out_keyword_does_not_change_known_topic_similarity(self):
        titles = {pid: f'Paper {pid}' for pid in ('a', 'b', 'c')}
        payload = {'queries': [{'id': pid, 'title': title} for pid, title in titles.items()],
                   'topics-keywords': {'a': {'topic:T1': 1.0}, 'b': {'topic:T2': 1.0},
                                       'c': {'topic:T1': 1.0, 'keyword:held-only': 1.0}}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'artifacts/goal3/openalex-aboutness.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(payload))
            with patch.object(features, 'ROOT', root):
                fit, held_out = features.openalex_aboutness_block(
                    ('a', 'b'), ('c',), titles, 'topics-keywords')
        np.testing.assert_array_equal((held_out @ fit.T).toarray(), [[1., 0.]])


if __name__ == '__main__':
    unittest.main()
