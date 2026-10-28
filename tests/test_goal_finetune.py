"""Fine-tuning driver contracts that do not require the GPU runtime."""
import unittest

import numpy as np

from reading_priority.goal import finetune, policy, protocol, runner


class TextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = protocol.load_training()

    def test_title_mode_is_exact_titles(self):
        texts = finetune.training_texts(self.dataset, 'title')
        self.assertEqual(len(texts), len(self.dataset.papers))
        for paper in self.dataset.papers[:20]:
            self.assertEqual(texts[paper.id], paper.title)

    def test_title_abstract_appends_usable_abstracts(self):
        if not finetune.features.ABSTRACTS.exists():
            self.skipTest('Change 05 abstract snapshot is not present')
        import json
        texts = finetune.training_texts(self.dataset, 'title-abstract')
        abstracts = {
            (row['dataset'], row['id']): row for row in
            (json.loads(line) for line in
             finetune.features.ABSTRACTS.read_text(encoding='utf-8').splitlines())
        }
        usable = [p for p in self.dataset.papers
                  if abstracts[('train', p.id)]['content_status'] == 'usable']
        self.assertGreater(len(usable), 100)
        for paper in usable[:10]:
            self.assertTrue(texts[paper.id].startswith(paper.title))
            self.assertIn(abstracts[('train', paper.id)]['abstract_text'], texts[paper.id])
        blank = [p for p in self.dataset.papers
                 if abstracts[('train', p.id)]['content_status'] != 'usable']
        for paper in blank[:10]:
            self.assertEqual(texts[paper.id], paper.title)

    def test_request_carries_no_outer_labels(self):
        built = protocol.ensure_splits(self.dataset)[:1]
        candidate = finetune.FineTune('layout-check', epochs=1)
        request = finetune.build_request(candidate, self.dataset, built,
                                         finetune.training_texts(self.dataset, 'title'))
        fold = request['folds'][0]
        allowed = set(fold['fit'])
        self.assertFalse(set(request['labels']) - allowed)
        self.assertFalse(set(fold['evaluate']) & set(request['labels']))
        self.assertFalse(set(fold['inner_evaluate']) & set(request['labels']))

    def test_inner_split_is_contained_and_grouped(self):
        built = protocol.ensure_splits(self.dataset)[:1]
        inner_fit, inner_evaluate = finetune.inner_split(self.dataset, built[0], 298)
        self.assertFalse(set(inner_fit) & set(inner_evaluate))
        self.assertEqual(set(inner_fit) | set(inner_evaluate), set(built[0].fit))
        self.assertEqual(len(inner_evaluate), 298)


def synthetic_payload(good_epoch=2, folds=3):
    rng = np.random.default_rng(7)
    ids = [str(i) for i in range(20)]
    inner, outer = {}, {}
    for fold in range(folds):
        inner[str(fold)] = {}
        outer[str(fold)] = {}
        for epoch in (1, 2, 3):
            gain = {i: float(rng.random()) for i in ids}
            prob = {i: float(rng.random()) for i in ids}
            if epoch == good_epoch:
                gain = {i: (int(i) % 5) / 4 for i in ids}
                prob = {i: (int(i) % 2) * 1.0 for i in ids}
            inner[str(fold)][str(epoch)] = {'ids': ids, 'gain': gain, 'prob': prob}
            outer[str(fold)][str(epoch)] = {'gain': gain, 'prob': prob}
    return {'candidate': 'synthetic', 'inner': inner, 'all_epochs': outer}


class TuningTests(unittest.TestCase):
    def test_tuning_selects_the_informative_epoch(self):
        labels = {str(i): 1 + (int(i) % 5) for i in range(20)}
        payload = synthetic_payload(good_epoch=2)
        point, mean, selections = finetune.tune_from_inner(payload, labels)
        self.assertIsInstance(point, policy.Policy)
        self.assertGreater(mean, 0.5)
        self.assertEqual({row['epoch'] for row in selections.values()}, {2})

    def test_policy_grid_is_declared(self):
        grid = finetune.policy_grid()
        self.assertEqual(len(grid), 20)
        self.assertIn(policy.Policy(blend=0.75, fraction=0.70), grid)


class PairedTests(unittest.TestCase):
    def _result(self, name, scores):
        rows = [{'seed': i, 'score': s, 'q': s, 'r': s, 'selected': 1, 'fraction': 0.5}
                for i, s in enumerate(scores)]
        return runner.Result(name, policy.Policy(), rows)

    def test_paired_interval_positive(self):
        base = self._result('base', [0.60] * 20)
        chal = self._result('chal', [0.63] * 20)
        stats = runner.paired(base, chal)
        self.assertAlmostEqual(stats['mean_delta'], 0.03, places=9)
        self.assertGreater(stats['t_ci_low'], 0.0)
        self.assertEqual(stats['wins'], 20)

    def test_paired_interval_straddles_zero(self):
        base = self._result('base', [0.60 + 0.01 * (i % 2) for i in range(20)])
        chal = self._result('chal', [0.60 + 0.01 * ((i + 1) % 2) for i in range(20)])
        stats = runner.paired(base, chal)
        self.assertAlmostEqual(stats['mean_delta'], 0.0, places=9)
        self.assertLessEqual(stats['t_ci_low'], 0.0)
        self.assertGreaterEqual(stats['t_ci_high'], 0.0)


if __name__ == '__main__':
    unittest.main()
