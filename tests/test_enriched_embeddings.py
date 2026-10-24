from dataclasses import replace
from types import SimpleNamespace
import unittest

from reading_priority.enriched_pilot.config import (
    frozen_model_document, load_config, load_semantic)
from reading_priority.enriched_pilot.embeddings import (
    _token_stats, embedding_material)
from reading_priority.enriched_pilot.snapshot import (
    DevelopmentTextPool, build_development_pool)


class EnrichedEmbeddingMaterialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.checksum = load_config('experiments/enriched_pilot.json')
        cls.semantic, _ = load_semantic(cls.config)
        cls.models = frozen_model_document(cls.config)
        cls.pool = build_development_pool(cls.config)

    def test_material_binds_exact_text_and_pool(self):
        material = embedding_material(self.config, self.checksum, self.pool,
                                      self.semantic, self.models)
        self.assertEqual(material['feature_input_identity'],
                         self.config['expected_identities']['feature_input_identity'])
        self.assertEqual(material['ordered_ids'], list(self.pool.ids))
        self.assertEqual(len(material['text_fingerprints']), 2196)
        self.assertEqual(material['encoder']['revision'],
                         'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a')

    def test_one_changed_abstract_changes_material(self):
        target_index = next(index for index, paper in enumerate(self.pool.papers)
                            if paper.usable_abstract)
        target = self.pool.papers[target_index]
        changed_paper = replace(
            target, text=target.text + ' one extra token',
            text_sha256='f' * 64)
        papers = list(self.pool.papers)
        papers[target_index] = changed_paper
        changed_pool = DevelopmentTextPool(
            ids=self.pool.ids, papers=tuple(papers),
            text_fingerprints=tuple((paper.id, paper.text_sha256)
                                    for paper in papers),
            metadata_fingerprints=self.pool.metadata_fingerprints,
            usable_ids=self.pool.usable_ids, fallback_ids=self.pool.fallback_ids,
            feature_input_identity=self.pool.feature_input_identity,
            snapshot_provenance_identity=self.pool.snapshot_provenance_identity,
            snapshot_index_sha256=self.pool.snapshot_index_sha256,
            snapshot_papers_sha256=self.pool.snapshot_papers_sha256)
        original = embedding_material(self.config, self.checksum, self.pool,
                                      self.semantic, self.models)
        changed = embedding_material(self.config, self.checksum, changed_pool,
                                     self.semantic, self.models)
        self.assertNotEqual(original, changed)
        self.assertNotEqual(original['text_fingerprints'],
                            changed['text_fingerprints'])

    def test_token_lengths_are_aligned_and_truncation_is_explicit(self):
        class Tokenizer:
            def __call__(self, texts, **kwargs):
                return {'length': [len(text.split()) + 2 for text in texts]}

        encoder = SimpleNamespace(profile={'max_tokens': 5},
                                  model=SimpleNamespace(tokenizer=Tokenizer()))
        lengths, truncated, maximum = _token_stats(
            encoder, ['one two three', 'one two three four five'])
        self.assertEqual(lengths, [5, 7])
        self.assertEqual(truncated, [1])
        self.assertEqual(maximum, 5)
