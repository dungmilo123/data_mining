"""Corpus validation and cache-identity guards for the token encoder.

Only the pure data/identity boundary is exercised here: stale current metadata,
abstract text/checksum changes and label-bearing corpora must fail, while a
changed abstract, per-abstract provenance, corpus file bytes or token length
must change the shard/cache identity.  The GPU encoder is never imported or run.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from reading_priority.data import ROOT

SPEC = importlib.util.spec_from_file_location(
    'memory_token_encoder', ROOT / 'runtimes/gpu/encode_memory_tokens.py')
ENCODER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ENCODER)

EXPECTED = (
    {'id': '1000', 'title': 'First paper', 'venue': 'kr', 'year': 2020,
     'authors': 'A. Author', 'doi': '10.1000/one', 'dataset': 'train'},
    {'id': '1001', 'title': 'Second paper', 'venue': 'lics', 'year': 2021,
     'authors': '', 'doi': '', 'dataset': 'train'},
    {'id': '2000', 'title': 'Third paper', 'venue': 'cav', 'year': 2022,
     'authors': 'C. Author', 'doi': '', 'dataset': 'test'},
)
ABSTRACTS = {'1000': 'Original abstract one.', '2000': 'Original abstract two.'}


def corpus_document():
    papers = []
    for row in EXPECTED:
        abstract = ABSTRACTS.get(row['id'])
        papers.append({
            **row,
            'abstract': abstract,
            'abstract_sha256': (
                None if abstract is None else ENCODER.sha256_text(abstract)),
            'abstract_provenance': (
                None if abstract is None else {'source': 'fixture'}),
        })
    return {
        'schema_version': 1,
        'kind': 'reading-priority-metadata-corpus',
        'papers': papers,
        'provenance': {'inputs': [{'role': 'fixture', 'path': 'fixture',
                                   'sha256': '0' * 64}]},
        'coverage': {'covered': 2, 'missing': 1},
    }


def identity_rows():
    return [{'id': row['id'], 'title': row['title']} for row in EXPECTED]


def validate(value):
    return ENCODER.validate_corpus(value, EXPECTED, path='fixture')


def cache_identity(corpus, max_length=256):
    rows = identity_rows()
    args = SimpleNamespace(batch_size=32, memory_fraction=0.6,
                           max_length=max_length)
    spec = ENCODER.base_spec(
        args, rows, {'train.csv': 'train', 'test_formatted.csv': 'test'},
        ENCODER.row_digests(rows), 'script',
        {'torch': 'torch-version', 'transformers': 'transformers-version'},
        corpus)
    return ENCODER.cache_identity(spec, rows)


class CorpusValidationTests(unittest.TestCase):
    def test_stale_current_metadata_is_rejected(self):
        for field, replacement in (
                ('title', 'Renamed paper'),
                ('venue', 'lpnmr'),
                ('year', 1999),
                ('authors', 'Someone Else'),
                ('doi', '10.1000/other'),
                ('dataset', 'test')):
            with self.subTest(field=field):
                value = corpus_document()
                value['papers'][1][field] = replacement
                with self.assertRaises(ENCODER.CorpusError):
                    validate(value)

    def test_reordered_or_short_corpus_is_rejected(self):
        value = corpus_document()
        value['papers'].reverse()
        with self.assertRaises(ENCODER.CorpusError):
            validate(value)
        value = corpus_document()
        value['papers'].pop()
        with self.assertRaises(ENCODER.CorpusError):
            validate(value)

    def test_abstract_text_and_checksum_must_agree(self):
        value = corpus_document()
        value['papers'][0]['abstract'] = 'Changed abstract text.'
        with self.assertRaises(ENCODER.CorpusError):
            validate(value)
        value = corpus_document()
        value['papers'][0]['abstract_sha256'] = '0' * 64
        with self.assertRaises(ENCODER.CorpusError):
            validate(value)
        value = corpus_document()
        value['papers'][0]['abstract_sha256'] = None
        with self.assertRaises(ENCODER.CorpusError):
            validate(value)
        value = corpus_document()
        value['papers'][1]['abstract_sha256'] = '0' * 64
        with self.assertRaises(ENCODER.CorpusError):
            validate(value)

    def test_label_bearing_corpus_is_rejected(self):
        for field in ('Label', 'rating', 'target', 'priority'):
            with self.subTest(field=field):
                value = corpus_document()
                value['papers'][0][field] = 5
                with self.assertRaises(ENCODER.CorpusError):
                    validate(value)
        value = corpus_document()
        value['papers'][0]['abstract_provenance']['ratings'] = [5]
        with self.assertRaises(ENCODER.CorpusError):
            validate(value)
        value = corpus_document()
        value['ratings'] = {'1000': 5}
        with self.assertRaises(ENCODER.CorpusError):
            validate(value)


class CacheIdentityTests(unittest.TestCase):
    def test_changed_abstract_invalidates_cache_identity(self):
        first = validate(corpus_document())
        changed = corpus_document()
        changed['papers'][0]['abstract'] = 'A different original abstract.'
        changed['papers'][0]['abstract_sha256'] = ENCODER.sha256_text(
            'A different original abstract.')
        second = validate(changed)
        self.assertNotEqual(cache_identity(first), cache_identity(second))

    def test_changed_abstract_provenance_invalidates_cache_identity(self):
        first = validate(corpus_document())
        changed = corpus_document()
        changed['papers'][0]['abstract_provenance'] = {'source': 'elsewhere'}
        second = validate(changed)
        self.assertNotEqual(cache_identity(first), cache_identity(second))

    def test_max_length_changes_cache_identity(self):
        corpus = validate(corpus_document())
        self.assertNotEqual(cache_identity(corpus, 64), cache_identity(corpus, 256))

    def test_corpus_file_bytes_are_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'corpus.json'
            path.write_text(json.dumps(corpus_document(), sort_keys=True),
                            encoding='utf-8')
            first = ENCODER.load_corpus(path, EXPECTED)
            path.write_text(json.dumps(corpus_document(), sort_keys=True,
                                       indent=2), encoding='utf-8')
            second = ENCODER.load_corpus(path, EXPECTED)
        self.assertNotEqual(first['file_sha256'], second['file_sha256'])
        self.assertEqual(first['document_sha256'], second['document_sha256'])
        self.assertNotEqual(cache_identity(first), cache_identity(second))


if __name__ == '__main__':
    unittest.main()
