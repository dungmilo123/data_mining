"""Training-memory labels must never expose the query's own paper or a holdout."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from reading_priority.data import ROOT
from reading_priority.goal.retrieval_data import RetrievalIndex

SPEC = importlib.util.spec_from_file_location(
    'rated_memory_worker', ROOT / 'runtimes/gpu/retrieval_worker.py')
WORKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKER)


class RatedMemoryLeakageTests(unittest.TestCase):
    def request(self):
        fit = [f'f{i}' for i in range(36)] + ['duplicate']
        ids = fit + ['inner', 'outer']
        titles = [f'Research paper {i}' for i in range(36)]
        titles += ['RESEARCH PAPER 0.', 'Inner validation paper', 'Outer validation paper']
        vectors = np.random.default_rng(42).normal(size=(len(ids), 12)).astype(np.float32)
        index = RetrievalIndex(ids, vectors, titles)
        fold = index.make_fold(42, fit, ['inner'], ['outer'],
                               {pid: i % 5 + 1 for i, pid in enumerate(fit)})
        request = {'token_cache': 'unused-for-request-validation.npz',
                   'groups': index.groups_by_id, 'seed': 20261030,
                   'source_sha256': 'synthetic-contract-fixture', 'memory_fraction': .6,
                   'hyper': {'epochs': 1, 'batch_size': 16, 'lr': .001,
                             'weight_decay': .01, 'hidden': 128, 'heads': 4,
                             'layers': 2, 'dropout': .2, 'support_count': 8,
                             'label_smoothing': .05, 'mode': 'retrieval'},
                   'folds': [fold]}
        WORKER.validate_request(request)
        return request

    def test_training_episode_cannot_read_another_id_of_its_own_paper(self):
        request = self.request()
        # The duplicate is a fitting row, but still the same paper as query f0.
        request['folds'][0]['neighbors']['f0'][20] = 'duplicate'
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)

    def test_unselected_candidate_cannot_be_a_held_out_reference(self):
        request = self.request()
        # Beyond evaluation's first eight, but training can sample this position.
        request['folds'][0]['neighbors']['f0'][20] = 'outer'
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)

    def test_population_label_map_is_not_a_legal_memory_store(self):
        request = self.request()
        request['folds'][0]['labels']['outer'] = 5
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)


class TokenCacheIdentityTests(unittest.TestCase):
    def test_declared_length_cannot_disagree_with_cached_states(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'inconsistent.npz'
            np.savez(path, ids=np.asarray(['paper']),
                     states=np.zeros((1, 64, 768), dtype=np.float16),
                     mask=np.ones((1, 64), dtype=np.bool_),
                     metadata=np.asarray(json.dumps({'max_length': 256})))
            with self.assertRaises(ValueError):
                WORKER.load_token_cache(path)


if __name__ == '__main__':
    unittest.main()
