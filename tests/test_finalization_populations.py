import unittest

from reading_priority.data import Paper
from reading_priority.finalization.config import FinalizationError
from reading_priority.finalization.populations import (confirmation_population,
                                                        development_population,
                                                        submission_population)


def _paper(index, title=None, venue='cav'):
    return Paper(str(index), title or f'Paper title number {index}', venue,
                 2020 + index % 5, '', '')


class PopulationTests(unittest.TestCase):
    def setUp(self):
        self.papers = tuple(_paper(index) for index in range(2494))
        self.labels = {paper.id: 1 + index % 5 for index, paper in enumerate(self.papers)}
        self.test = tuple(_paper(10000 + index) for index in range(596))
        self.reserved = [paper.id for paper in self.papers[2196:]]
        self.manifest = {
            'partitions': [
                {'id': 'reserved-final-0', 'role': 'reserved-final',
                 'train_ids': [paper.id for paper in self.papers[:2196]],
                 'validation_ids': self.reserved},
                {'id': 'development-matched-0', 'role': 'development-matched',
                 'train_ids': [paper.id for paper in self.papers[:1898]],
                 'validation_ids': [paper.id for paper in self.papers[1898:2196]]},
            ]
        }

    def test_confirmation_boundaries_and_hidden_labels(self):
        population = confirmation_population(self.manifest, self.papers, self.labels)
        self.assertEqual(len(population.fit_ids), 2196)
        self.assertEqual(len(population.predict_ids), 298)
        self.assertTrue(set(population.fit_ids).isdisjoint(population.reserved_ids))
        self.assertEqual(set(population.labels), set(population.fit_ids))
        self.assertFalse(set(population.labels) & set(population.predict_ids))
        with self.assertRaises(FinalizationError):
            population.require_fit(population.predict_ids)
        with self.assertRaises(FinalizationError):
            population.labels_for_fit(population.predict_ids)
        with self.assertRaises(FinalizationError):
            population.require_predict(population.fit_ids)

    def test_development_keeps_iclp_and_full_complement(self):
        papers = tuple(_paper(index, venue='iclp' if index < 100 else 'cav')
                       for index in range(2494))
        population = development_population(self.manifest, papers, self.labels,
                                            'development-matched-0')
        self.assertEqual(len(population.fit_ids), 1898)
        self.assertEqual(len(population.predict_ids), 298)
        self.assertTrue(any(papers[int(identity)].venue == 'iclp'
                            for identity in population.fit_ids))
        with self.assertRaises(FinalizationError):
            development_population(self.manifest, papers, self.labels, 'reserved-final-0')

    def test_confirmation_rejects_reserved_title_group_in_fit(self):
        papers = list(self.papers)
        papers[0] = _paper(0, title=papers[2196].title)
        with self.assertRaises(FinalizationError):
            confirmation_population(self.manifest, tuple(papers), self.labels)

    def test_submission_boundaries(self):
        population = submission_population(self.papers, self.test, self.labels)
        self.assertEqual(len(population.fit_ids), 2494)
        self.assertEqual(len(population.predict_ids), 596)
        self.assertEqual(set(population.labels), set(population.fit_ids))
        with self.assertRaises(FinalizationError):
            population.require_predict(population.fit_ids)
        overlap = tuple([self.papers[0]]) + self.test[1:]
        with self.assertRaises(FinalizationError):
            submission_population(self.papers, overlap, self.labels)
