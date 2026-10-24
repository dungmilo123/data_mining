import unittest

import numpy as np

from reading_priority.data import Paper
from reading_priority.finalization.adapters import (FitInputs, fit_candidate,
                                                    fit_classical, fit_historical)
from reading_priority.finalization.config import FinalizationError, load_config
from reading_priority.finalization.kernels import rbf_kernel as scoped_rbf
from reading_priority.historical_ensemble.config import load_config as load_ensemble
from reading_priority.historical_ensemble.models import rbf as historical_rbf
from reading_priority.semantic import load_config as load_semantic
from reading_priority.semantic_models import rbf_kernel as default_rbf


class FakeStore:
    identity = 'fake-vector-identity'
    payload_identity = {'format': 'fake', 'encoders': ['bge']}

    def __init__(self, encoders=('bge',)):
        self.encoders = set(encoders)
        self.pool = self

    def request(self, papers):
        return tuple(paper.id for paper in papers)

    def has_encoder(self, encoder):
        return encoder in self.encoders

    def lookup(self, encoder, papers):
        if encoder not in self.encoders:
            raise FinalizationError('missing encoder')
        rows = []
        for paper in papers:
            seed = sum(ord(character) for character in paper.title)
            values = np.random.default_rng(seed).normal(size=768)
            values /= np.linalg.norm(values)
            rows.append(values)
        return np.stack(rows).astype(np.float32)


def _papers(count, prefix='train'):
    return tuple(Paper(f'{prefix}-{index}', f'{prefix} title number {index}', 'cav',
                       2020 + index % 3, 'Author, Other' if index % 4 else '', '')
                 for index in range(count))


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/finalization.json')
        cls.classical_config = __import__(
            'reading_priority.classical', fromlist=['load_config']).load_config(
                'experiments/classical.json')[0]
        cls.semantic_config, _ = load_semantic('experiments/semantic.json')
        cls.ensemble_config, _ = load_ensemble('experiments/ensemble.json')

    def _inputs(self, phase, train, predict, labels, store=None):
        train_papers = _papers(train)
        predict_papers = _papers(predict, 'predict')
        return FitInputs(phase, train_papers, predict_papers,
                         {paper.id: labels[index % 5]
                          for index, paper in enumerate(train_papers)}, store)

    def test_classical_fixed_fit_and_policy(self):
        candidate = self.config['candidates'][0]
        inputs = self._inputs('development', 200, 50, [1, 2, 3, 4, 5])
        output = fit_classical(candidate, inputs, self.classical_config)
        self.assertEqual(output.selection['n_selected'], 35)
        self.assertEqual(len(output.selection['selected_ids']), 35)
        self.assertTrue(all(value == int(value) for _, value in
                            output.selection['priority']))
        self.assertEqual(output.info['model_fits'], 1)

    def test_semantic_fit_uses_bge_only_and_ceil_count(self):
        candidate = self.config['candidates'][1]
        inputs = self._inputs('confirmation', 120, 40, [1, 2, 3, 4, 5],
                              FakeStore(('bge',)))
        output = fit_candidate(candidate, inputs, self.classical_config,
                               self.semantic_config, self.ensemble_config)
        self.assertEqual(output.selection['n_selected'], 28)
        self.assertEqual(output.selection['config_id'], 'top-blend-f0.70-a0.75')
        self.assertEqual(output.info['gain_fits'], 1)
        self.assertEqual(output.info['required_encoders'], ['bge'])

    def test_bge_only_never_fits_mpnet_or_ablation(self):
        candidate = self.config['candidates'][2]
        inputs = self._inputs('confirmation', 100, 30, [1, 2, 3, 4, 5],
                              FakeStore(('bge',)))
        import reading_priority.finalization.adapters as adapters
        original = adapters.fit_mpnet_svr
        adapters.fit_mpnet_svr = lambda *args, **kwargs: \
            (_ for _ in ()).throw(AssertionError('MPNet must not be fitted'))
        try:
            output = fit_historical(candidate, inputs, self.ensemble_config)
        finally:
            adapters.fit_mpnet_svr = original
        self.assertEqual(output.selection['n_selected'], 20)
        self.assertEqual(output.info['fit_counts'],
                         {'feature_fits': 3, 'bge_mixed_krr': 1})

    def test_historical_full_fits_four_heads_and_combines(self):
        candidate = self.config['candidates'][3]
        inputs = self._inputs('confirmation', 100, 30, [1, 2, 3, 4, 5],
                              FakeStore(('bge', 'mpnet')))
        output = fit_historical(candidate, inputs, self.ensemble_config)
        self.assertEqual(output.selection['n_selected'], 20)
        self.assertEqual(output.info['fit_counts']['mpnet_svr'], 1)
        self.assertEqual(output.info['fit_counts']['lexical_ridge'], 1)
        self.assertEqual(output.info['fit_counts']['bge_mixed_krr'], 1)

    def test_finalizer_kernel_scope_retains_default_rejection(self):
        values = np.arange(1899 * 2, dtype=np.float64).reshape(1899, 2)
        with self.assertRaises(ValueError):
            default_rbf(values, values, 2.0)
        with self.assertRaises(ValueError):
            historical_rbf(values, values, 2.0)
        matrix = scoped_rbf(values, values, 2.0, 2196)
        self.assertEqual(matrix.shape, (1899, 1899))
        left = np.random.default_rng(0).normal(size=(100, 4))
        right = np.random.default_rng(1).normal(size=(80, 4))
        expected = default_rbf(left, right, 2.0)
        actual = scoped_rbf(left, right, 2.0, 2196)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
