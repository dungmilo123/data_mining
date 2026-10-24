import copy
import unittest

from reading_priority.abstract_enrichment.metadata import (
    build_manifest, development_guard, development_labels, load_acquisition_papers,
    manifest_index, population_ids, prepare_references, reserved_ids,
    validate_accepted_protocol)
from reading_priority.abstract_enrichment.matching import build_query_plan
from reading_priority.classical import FinalLabelAccessError
from tests.abstract_fixtures import config_and_checksum, prepared_references


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.checksum = config_and_checksum()
        cls.references = prepared_references()

    def test_real_manifest_has_exact_populations_and_no_labels(self):
        manifest = self.references['manifest']
        self.assertEqual(manifest['populations']['train'], 2494)
        self.assertEqual(manifest['populations']['test'], 596)
        self.assertEqual(manifest['populations']['total'], 3090)
        self.assertEqual(len(manifest['papers']), 3090)
        self.assertFalse(manifest['labels_included'])
        self.assertEqual(len({item['id'] for item in manifest['papers']}), 3090)
        for item in manifest['papers']:
            self.assertEqual(set(item), {
                'id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset',
                'metadata_fingerprint'})
            self.assertNotIn('Label', item)
            self.assertNotIn('label', item)

    def test_exact_metadata_fingerprints_and_sorted_ids(self):
        manifest = self.references['manifest']
        self.assertEqual(manifest['ordered_ids'], sorted(manifest['ordered_ids']))
        index = manifest_index(manifest)
        for item in manifest['papers']:
            paper = type('P', (), {key: item[key] for key in (
                'id', 'title', 'venue', 'year', 'authors', 'doi')})()
            from reading_priority.abstract_enrichment.metadata import paper_fingerprint
            self.assertEqual(item['metadata_fingerprint'],
                             paper_fingerprint(paper))
        self.assertEqual(index['0']['dataset'], 'train')

    def test_unchanged_ten_outer_thirty_inner_memberships(self):
        protocol = self.references['protocol']
        self.assertEqual(protocol['outer_count'], 10)
        self.assertEqual(protocol['inner_count'], 30)
        self.assertEqual(protocol['development_size'], 2196)
        self.assertEqual(protocol['reserved_final_size'], 298)
        self.assertEqual(len(protocol['memberships']), 41)
        reserved = [partition for partition in protocol['memberships'].values()
                    if partition['role'] == 'reserved-final']
        self.assertEqual(len(reserved), 1)
        for partition in protocol['memberships'].values():
            self.assertIn('validation_ids', partition)
            self.assertIn('train_ids', partition)
        self.assertTrue(protocol['memberships']['development-matched-0'][
            'validation_ids'])

    def test_populations_distinguish_train_development_and_test(self):
        populations = population_ids(self.references['manifest'], self.config)
        self.assertEqual(len(populations['train']), 2494)
        self.assertEqual(len(populations['development']), 2196)
        self.assertEqual(len(populations['test']), 596)
        self.assertEqual(len(populations['reserved_final']), 298)
        self.assertEqual(set(populations['train']),
                         set(populations['development'])
                         | set(populations['reserved_final']))
        self.assertEqual(set(populations['test']),
                         {item['id'] for item in self.references['manifest'][
                             'papers'] if item['dataset'] == 'test'})


class LabelBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = config_and_checksum()
        cls.references = prepared_references()
        cls.papers = load_acquisition_papers()
        cls.guard = development_guard(cls.config, cls.papers)
        cls.reserved = reserved_ids(cls.config)

    def test_development_labels_are_available_only_through_guard(self):
        populations = population_ids(self.references['manifest'], self.config)
        labels = development_labels(self.guard, self.papers,
                                    populations['development'][:10])
        self.assertEqual(len(labels), 10)
        self.assertTrue(all(1 <= value <= 5 for value in labels.values()))

    def test_reserved_and_test_lookups_raise(self):
        reserved_id = sorted(self.reserved)[0]
        with self.assertRaises(FinalLabelAccessError):
            self.guard.labels_for([reserved_id])
        with self.assertRaises(FinalLabelAccessError):
            self.guard.labels_for(['999999'])

    def test_perturbed_labels_cannot_change_queries_or_metadata_identity(self):
        train_ids = {item['id'] for item in self.references['manifest']['papers']
                     if item['dataset'] == 'train'}
        train = [paper for paper in self.papers if paper.id in train_ids]
        test = [paper for paper in self.papers if paper.id not in train_ids]
        manifest_one = build_manifest(train, test)
        plan_one = build_query_plan(manifest_one, self.config)
        manifest_two = build_manifest(tuple(reversed(train)), tuple(reversed(test)))
        plan_two = build_query_plan(manifest_two, self.config)
        self.assertEqual(manifest_one['metadata_fingerprint'],
                         manifest_two['metadata_fingerprint'])
        self.assertEqual(plan_one, plan_two)
        perturbed = {identity: 5 for identity in train_ids}
        alternate = type(self.guard).from_mapping(
            perturbed, self.guard.reserved_ids)
        first = sorted(train_ids)[0]
        self.assertNotEqual(alternate.labels_for([first])[first],
                            self.guard.labels_for([first])[first])
        self.assertEqual(build_query_plan(manifest_one, self.config), plan_one)

if __name__ == '__main__':
    unittest.main()
