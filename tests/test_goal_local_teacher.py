"""Behavioral contracts for the local instruction-model teacher dispatcher.

These tests exercise the label boundary, label-blind retrieval, inner-only
policy choice, model/source/cache rejection and the shared worker validation
interface.  They never load the teacher model, touch the network, read the
original CSV or launch a worker subprocess.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import goal_local_teacher as lt  # noqa: E402
from reading_priority.goal import policy  # noqa: E402
from reading_priority.goal.retrieval_data import RetrievalIndex  # noqa: E402

IDS = ('a', 'a2', 'm', 'n', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j',
       'k', 'l', 'q', 'q2')
TITLES = ('Alpha paper', ' ALPHA  paper', 'Mu paper', 'Nu paper',
          'Beta paper', 'Gamma paper', 'Delta paper', 'Epsilon paper',
          'Zeta paper', 'Eta paper', 'Theta paper', 'Iota paper',
          'Kappa paper', 'Lambda paper', 'Nuance paper', 'Shared title',
          ' SHARED  TITLE!')
VECTORS = np.asarray([
    [0.2, 0.98],   # a: canonical alpha representative, deliberately weaker
    [1.0, 0.0],    # a2: same title group, higher similarity
    [1.0, 0.0],    # m
    [1.0, 0.0],    # n: exact score tie with m
    [0.9, 0.1],    # b
    [0.8, 0.2],    # c
    [0.7, 0.3],    # d
    [0.6, 0.4],    # e
    [0.5, 0.5],    # f
    [0.4, 0.6],    # g
    [0.3, 0.7],    # h
    [0.2, 0.8],    # i
    [0.1, 0.9],    # j
    [-0.1, 0.9],   # k
    [0.05, 0.95],  # l
    [1.0, 0.0],    # q
    [0.9, 0.1],    # q2 (same normalized title as q)
], dtype=np.float32)
FIT = tuple(paper_id for paper_id in IDS if paper_id not in ('q', 'q2'))
LABELS = {paper_id: 1 + position % 5 for position, paper_id in enumerate(IDS)}
LABELS['q'] = 4
LABELS['q2'] = 2
TITLES_BY_ID = dict(zip(IDS, TITLES))


def build_index():
    return RetrievalIndex(IDS, VECTORS, TITLES)


def build_dataset(labels=None):
    papers = tuple(SimpleNamespace(id=paper_id, title=TITLES_BY_ID[paper_id])
                   for paper_id in IDS)
    return SimpleNamespace(papers=papers,
                           labels=dict(LABELS) if labels is None else labels)


def request_kwargs(index=None, dataset=None, *, queries=('q',), mode='rated',
                   stage='inner', hyper=None):
    index = build_index() if index is None else index
    dataset = build_dataset() if dataset is None else dataset
    references = lt.nearest_references(index, list(queries), FIT)
    fit_rows = lt.build_fit_rows(dataset, TITLES_BY_ID, FIT, mode)
    query_rows = lt.build_query_rows(TITLES_BY_ID, list(queries), references)
    return {
        'fold_seed': 42,
        'stage': stage,
        'mode': mode,
        'source_sha256': 'a' * 64,
        'protocol_digest': lt.PROTOCOL_DIGEST,
        'model_manifest': '/tmp/local-teacher-model-manifest.json',
        'model_manifest_sha256': 'b' * 64,
        'fit': fit_rows,
        'queries': query_rows,
        'hyper': lt.default_hyper() if hyper is None else hyper,
    }


def build_request(**overrides):
    kwargs = request_kwargs()
    kwargs.update(overrides)
    return lt.build_request(**kwargs)


def rows_for(items):
    return [{'id': paper_id, 'class_probs': probs} for paper_id, probs in items]


class LabelBoundaryTests(unittest.TestCase):

    def test_fitting_labels_are_the_only_labels_read(self):
        class GuardedLabels(dict):
            def __getitem__(self, key):
                if key in {'q', 'q2'}:
                    raise AssertionError(f'held-out label {key!r} was read')
                return super().__getitem__(key)

        guarded = GuardedLabels(LABELS)
        rows = lt.build_fit_rows(build_dataset(), TITLES_BY_ID, FIT, 'rated',
                                 labels=guarded)
        self.assertEqual({row['id'] for row in rows}, set(FIT))

    def test_missing_fitting_label_is_rejected(self):
        labels = dict(LABELS)
        labels.pop(FIT[0])
        with self.assertRaises(ValueError):
            lt.build_fit_rows(build_dataset(), TITLES_BY_ID, FIT, 'rated',
                              labels=labels)

    def test_neutral_mode_replaces_every_fit_label_with_three(self):
        dataset = build_dataset()
        rows = lt.build_fit_rows(dataset, TITLES_BY_ID, FIT, 'neutral')
        self.assertTrue(all(row['label'] == 3 for row in rows))
        request = build_request(mode='neutral', fit=rows,
                                queries=lt.build_query_rows(
                                    TITLES_BY_ID, ['q'],
                                    lt.nearest_references(build_index(), ['q'], FIT)))
        self.assertTrue(all(row['label'] == 3 for row in request['fit']))
        lt.validate_worker_request(request)
        broken = copy.deepcopy(rows)
        broken[0]['label'] = 4
        with self.assertRaises(ValueError):
            build_request(mode='neutral', fit=broken)

    def test_query_label_or_extra_fit_key_is_rejected(self):
        bad_query = copy.deepcopy(request_kwargs()['queries'])
        bad_query[0]['label'] = 5
        with self.assertRaises(ValueError):
            build_request(queries=bad_query)
        bad_fit = copy.deepcopy(request_kwargs()['fit'])
        bad_fit[0]['gain'] = .5
        with self.assertRaises(ValueError):
            build_request(fit=bad_fit)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build_index()
        cls.references = lt.nearest_references(cls.index, ['q'], FIT)['q']

    def test_exactly_twelve_unique_fit_groups_without_the_query_group(self):
        self.assertEqual(len(self.references), lt.REFERENCE_COUNT)
        self.assertEqual(len(set(self.references)), lt.REFERENCE_COUNT)
        self.assertTrue(set(self.references) <= set(FIT))
        groups = [lt.splits.normalize_title(TITLES_BY_ID[paper_id])
                  for paper_id in self.references]
        self.assertEqual(len(set(groups)), lt.REFERENCE_COUNT)
        self.assertNotIn(lt.splits.normalize_title(TITLES_BY_ID['q']), groups)

    def test_canonical_min_lex_group_representative_and_exact_id_ties(self):
        self.assertEqual(self.references[:2], ['m', 'n'])
        # a2 is closer to q, but a is the min-lex representative of the shared
        # alpha group and is the only alpha reference emitted.
        self.assertIn('a', self.references)
        self.assertNotIn('a2', self.references)
        representations = lt.canonical_representatives(self.index, FIT)
        self.assertEqual(representations['alpha paper'], 'a')
        self.assertEqual(len(representations), 14)

    def test_query_group_may_repeat_and_own_fit_group_is_excluded(self):
        repeated = lt.nearest_references(self.index, ['q2'], FIT)['q2']
        self.assertNotIn('q', repeated)
        self.assertNotIn('q2', repeated)
        own = lt.nearest_references(self.index, ['a2'], FIT)['a2']
        self.assertNotIn('a', own)
        self.assertNotIn('a2', own)
        self.assertEqual(len(own), lt.REFERENCE_COUNT)

    def test_request_rejects_noncanonical_duplicate_and_short_reference_lists(self):
        references = list(self.references)
        noncanonical = list(references)
        noncanonical[noncanonical.index('a')] = 'a2'
        with self.assertRaises(ValueError):
            build_request(queries=lt.build_query_rows(
                TITLES_BY_ID, ['q'], {'q': noncanonical}))
        duplicate_group = list(references)
        duplicate_group[-1] = 'a2'
        with self.assertRaises(ValueError):
            build_request(queries=lt.build_query_rows(
                TITLES_BY_ID, ['q'], {'q': duplicate_group}))
        with self.assertRaises(ValueError):
            build_request(queries=lt.build_query_rows(
                TITLES_BY_ID, ['q'], {'q': references[:-1]}))



class RequestBindingTests(unittest.TestCase):
    def test_invalid_source_protocol_seed_stage_mode_or_manifest_is_rejected(self):
        base = request_kwargs()
        bad_values = {
            'source_sha256': ('A' * 64, 'a' * 63),
            'protocol_digest': ('0' * 64,),
            'fold_seed': (41, 62),
            'stage': ('outer',),
            'mode': ('fixed-origin',),
        }
        for field, values in bad_values.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    kwargs = dict(base)
                    kwargs[field] = value
                    with self.assertRaises(ValueError):
                        lt.build_request(**kwargs)
        for manifest in ('relative.json', '', 5):
            with self.subTest(manifest=manifest):
                kwargs = dict(base)
                kwargs['model_manifest'] = manifest
                with self.assertRaises(ValueError):
                    lt.build_request(**kwargs)
        for digest_value in ('z' * 64, 'b' * 63):
            kwargs = dict(base)
            kwargs['model_manifest_sha256'] = digest_value
            with self.assertRaises(ValueError):
                lt.build_request(**kwargs)

    def test_hyper_is_frozen(self):
        for key, value in (('references', 11), ('max_length', 1024),
                           ('memory_fraction', .7), ('seed', 1)):
            with self.subTest(key=key):
                hyper = lt.default_hyper()
                hyper[key] = value
                with self.assertRaises(ValueError):
                    build_request(hyper=hyper)

    def test_fit_query_id_and_group_intersections_are_rejected(self):
        queries = copy.deepcopy(request_kwargs()['queries'])
        queries[0]['id'] = 'a'
        with self.assertRaises(ValueError):
            build_request(queries=queries)
        queries = copy.deepcopy(request_kwargs()['queries'])
        queries[0]['title'] = 'Alpha paper'
        queries[0]['group'] = 'alpha paper'
        with self.assertRaises(ValueError):
            build_request(queries=queries)
        queries = copy.deepcopy(request_kwargs()['queries'])
        queries[0]['group'] = 'not the canonical group'
        with self.assertRaises(ValueError):
            build_request(queries=queries)
        fit = copy.deepcopy(request_kwargs()['fit'])
        fit[0]['group'] = 'wrong group'
        with self.assertRaises(ValueError):
            build_request(fit=fit)


class PolicyDecisionTests(unittest.TestCase):
    def test_outer_scoring_reuses_policy_and_reports_full_diagnostics(self):
        ids = ['a', 'b', 'c', 'd']
        labels = {'a': 5, 'b': 3, 'c': 1, 'd': 2}
        rows = rows_for([
            ('a', [0, 0, 0, 0, 1]),
            ('b', [0, 0, 1, 0, 0]),
            ('c', [1, 0, 0, 0, 0]),
            ('d', [0, 1, 0, 0, 0])])
        chosen = policy.Policy(blend=1, fraction=.5, order='blend')
        scored = lt.score_outer_rows(rows, ids, labels, chosen)
        self.assertEqual(scored['metrics']['selected'], 2)
        self.assertAlmostEqual(scored['metrics']['r'], 2 / 3)
        self.assertEqual(scored['priorities'], {'a': 2.0, 'b': 1.0,
                                                'c': 0.0, 'd': 0.0})
        self.assertEqual(scored['diagnostics']['selected_ids'], ['a', 'b'])
        self.assertEqual(scored['diagnostics']['missed_worthwhile_ids'], ['d'])
        self.assertEqual(scored['diagnostics']['false_inclusion_ids'], [])
        with self.assertRaises(ValueError):
            lt.score_outer_rows(rows[:-1], ids, labels, chosen)

    def test_probability_utility_boundaries(self):
        values = lt.probability_utility([
            {'id': 'one', 'class_probs': [1, 0, 0, 0, 0]},
            {'id': 'two', 'class_probs': [0, 1, 0, 0, 0]},
            {'id': 'three', 'class_probs': [0, 0, 1, 0, 0]},
            {'id': 'five', 'class_probs': [0, 0, 0, 0, 1]},
            {'id': 'flat', 'class_probs': [.2, .2, .2, .2, .2]},
        ])
        self.assertAlmostEqual(values['gain']['one'], 0.0)
        self.assertAlmostEqual(values['prob']['one'], 0.0)
        self.assertAlmostEqual(values['gain']['two'], .25)
        self.assertAlmostEqual(values['prob']['two'], 1.0)
        self.assertAlmostEqual(values['gain']['three'], .5)
        self.assertAlmostEqual(values['gain']['five'], 1.0)
        self.assertAlmostEqual(values['gain']['flat'], .5)
        self.assertAlmostEqual(values['prob']['flat'], .8)
        with self.assertRaises(ValueError):
            lt.probability_utility([{'id': 'bad',
                                     'class_probs': [0.5] * 5 + [0.1]}])
        with self.assertRaises(ValueError):
            lt.probability_utility([{'id': 'x', 'class_probs': [1.2, -0.2, 0, 0, 0]}])
        with self.assertRaises(ValueError):
            lt.probability_utility([
                {'id': 'x', 'class_probs': [1, 0, 0, 0, 0]},
                {'id': 'x', 'class_probs': [1, 0, 0, 0, 0]}])

    def test_fraction_boundary_selects_exactly_the_worthwhile_half(self):
        labels = {f'h{position}': 5 for position in range(5)}
        labels.update({f'l{position}': 1 for position in range(5)})
        rows = rows_for([(paper_id, [0, 0, 0, 0, 1] if paper_id.startswith('h')
                          else [1, 0, 0, 0, 0]) for paper_id in labels])
        choice = lt.choose_policy({42: rows}, labels)
        self.assertEqual(choice['policy']['fraction'], .5)
        self.assertEqual(choice['policy']['blend'], 0)
        self.assertAlmostEqual(choice['inner_mean'], 1.0)

    def test_weight_boundary_and_first_best_tie(self):
        labels = {'z': 5, 'w': 1, 'x': 5, 'y': 1}
        rows = rows_for([
            ('z', [0, 0, 0, 0, 1]),          # gain 1.0, P(>1)=1
            ('w', [.2, 0, .8, 0, 0]),        # gain 0.4, P(>1)=0.8
            ('x', [.5, 0, 0, 0, .5]),        # gain 0.5, P(>1)=0.5
            ('y', [1, 0, 0, 0, 0])])         # gain 0.0, P(>1)=0.0
        choice = lt.choose_policy({42: rows}, labels)
        self.assertEqual(choice['policy']['blend'], 1)
        self.assertEqual(choice['policy']['fraction'], .4)
        self.assertAlmostEqual(choice['inner_mean'], 1.0)
        # All-prior-one inputs cannot show any discriminating signal; every
        # candidate ties at zero and the first grid entry is frozen.
        flat = rows_for([('a', [1, 0, 0, 0, 0]), ('b', [1, 0, 0, 0, 0]),
                         ('c', [1, 0, 0, 0, 0]), ('d', [1, 0, 0, 0, 0])])
        tied = lt.choose_policy({42: flat},
                                {'a': 1, 'b': 1, 'c': 1, 'd': 1})
        self.assertEqual(tied['policy']['fraction'], .4)
        self.assertEqual(tied['policy']['blend'], 0)
        self.assertAlmostEqual(tied['inner_mean'], 0.0)

    def test_inner_policy_cannot_pool_other_outer_folds(self):
        # A different fold's inner set may contain this fold's outer papers.
        # Pooling both choices would then tune this fold on its held-out truth.
        own = rows_for([('a', [0, 0, 0, 0, 1]),
                        ('b', [1, 0, 0, 0, 0])])
        foreign = rows_for([('outer-42', [0, 0, 0, 0, 1]),
                            ('other', [1, 0, 0, 0, 0])])
        with self.assertRaises(ValueError):
            lt.choose_policy({42: own, 43: foreign},
                             {'a': 5, 'b': 1, 'outer-42': 4, 'other': 1})

    def test_outer_labels_are_never_consulted(self):
        class ForbiddenOuter(dict):
            def __getitem__(self, key):
                if key.startswith('outer'):
                    raise AssertionError('outer label was read during choice')
                return super().__getitem__(key)

        rows = rows_for([('a', [0, 0, 0, 0, 1]), ('b', [1, 0, 0, 0, 0])])
        labels = ForbiddenOuter({'a': 5, 'b': 1,
                                 'outer-1': 4, 'outer-2': 2})
        choice = lt.choose_policy({42: rows}, labels)
        self.assertEqual(choice['policy']['fraction'], .4)

    def test_inner_choice_is_frozen_and_stale_choice_is_refused(self):
        labels = {'a': 5, 'b': 1}
        rows = rows_for([('a', [0, 0, 0, 0, 1]), ('b', [1, 0, 0, 0, 0])])
        choice = lt.choose_policy({42: rows}, labels)
        request = build_request()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'choice.json'
            payload = lt.write_inner_choice(path, choice, {42: request})
            before = path.read_bytes()
            self.assertEqual(lt.write_inner_choice(path, choice, {42: request}),
                             payload)
            stale = copy.deepcopy(choice)
            stale['policy']['fraction'] = 1.0
            with self.assertRaises(RuntimeError):
                lt.write_inner_choice(path, stale, {42: request})
            self.assertEqual(path.read_bytes(), before)


class AggregateCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.request = lt.build_request(**request_kwargs(queries=('q', 'q2')))
        cls.payload = cls.aggregate(cls.request)

    @staticmethod
    def aggregate(request):
        rows = [{
            'id': query['id'],
            'references': list(query['references']),
            'class_logits': [0.0] * 5,
            'class_probs': [.2] * 5,
            'digit_mass': .5,
            'tokens': 10,
        } for query in request['queries']]
        return {
            'schema_version': 1,
            'kind': 'local-rating-teacher-predictions',
            'request_sha256': lt.request_digest(request),
            'source_sha256': request['source_sha256'],
            'model_manifest_sha256': request['model_manifest_sha256'],
            'fold_seed': request['fold_seed'],
            'stage': request['stage'],
            'mode': request['mode'],
            'rows': rows,
            'resources': {'device': 'test'},
        }

    def test_shared_worker_accepts_request_and_aggregate(self):
        lt.validate_worker_request(self.request)
        lt.validate_cached_aggregate(self.payload, self.request)
        labelled = copy.deepcopy(self.request)
        labelled['queries'][0]['label'] = 5
        with self.assertRaises(ValueError):
            lt.validate_worker_request(labelled)

    def test_stale_request_source_model_stage_or_mode_is_rejected(self):
        mutations = {
            'source_sha256': 'c' * 64,
            'model_manifest_sha256': 'd' * 64,
            'fold_seed': 43,
            'stage': 'full',
            'mode': 'neutral',
            'request_sha256': 'e' * 64,
        }
        for field, value in mutations.items():
            with self.subTest(field=field):
                payload = copy.deepcopy(self.payload)
                payload[field] = value
                with self.assertRaises(ValueError):
                    lt.validate_aggregate_bindings(payload, self.request)
        changed_request = copy.deepcopy(self.request)
        changed_request['source_sha256'] = 'f' * 64
        with self.assertRaises(ValueError):
            lt.validate_aggregate_bindings(self.payload, changed_request)

    def test_row_order_references_and_query_identity_are_bound(self):
        reversed_rows = copy.deepcopy(self.payload)
        reversed_rows['rows'].reverse()
        with self.assertRaises(ValueError):
            lt.validate_aggregate_bindings(reversed_rows, self.request)
        altered = copy.deepcopy(self.payload)
        altered['rows'][0]['references'][0] = 'q2'
        with self.assertRaises(ValueError):
            lt.validate_aggregate_bindings(altered, self.request)
        renamed = copy.deepcopy(self.payload)
        renamed['rows'][0]['id'] = 'not-the-query'
        with self.assertRaises(ValueError):
            lt.validate_aggregate_bindings(renamed, self.request)
        extra_label = copy.deepcopy(self.payload)
        extra_label['rows'][0]['label'] = 5
        with self.assertRaises(ValueError):
            lt.validate_aggregate_bindings(extra_label, self.request)
        truncated = copy.deepcopy(self.payload)
        truncated['rows'] = truncated['rows'][:-1]
        with self.assertRaises(ValueError):
            lt.validate_aggregate_bindings(truncated, self.request)

    def test_nonfinite_probability_logit_count_and_mass_are_rejected(self):
        cases = []
        bad_sum = copy.deepcopy(self.payload)
        bad_sum['rows'][0]['class_probs'] = [.2, .2, .2, .2, .3]
        cases.append(bad_sum)
        not_softmax = copy.deepcopy(self.payload)
        not_softmax['rows'][0]['class_logits'] = [100.0, 0.0, 0.0, 0.0, 0.0]
        cases.append(not_softmax)
        nonfinite = copy.deepcopy(self.payload)
        nonfinite['rows'][0]['class_logits'][0] = float('nan')
        cases.append(nonfinite)
        bad_tokens = copy.deepcopy(self.payload)
        bad_tokens['rows'][0]['tokens'] = 0
        cases.append(bad_tokens)
        bad_mass = copy.deepcopy(self.payload)
        bad_mass['rows'][0]['digit_mass'] = 1.1
        cases.append(bad_mass)
        bad_resources = copy.deepcopy(self.payload)
        bad_resources['resources'] = []
        cases.append(bad_resources)
        for payload in cases:
            with self.assertRaises(ValueError):
                lt.validate_aggregate_bindings(payload, self.request)

    def test_existing_invalid_aggregate_is_refused_without_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result-42.json'
            path.write_text(json.dumps(self.payload), encoding='utf-8')
            self.assertEqual(lt.read_aggregate(path, self.request), self.payload)
            stale = copy.deepcopy(self.payload)
            stale['source_sha256'] = '0' * 64
            path.write_text(json.dumps(stale), encoding='utf-8')
            before = path.read_bytes()
            with self.assertRaises(RuntimeError):
                lt.read_aggregate(path, self.request)
            self.assertEqual(path.read_bytes(), before)

    def test_run_stage_reuses_a_valid_aggregate_without_a_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            (stage / 'result-42.json').write_text(json.dumps(self.payload),
                                                  encoding='utf-8')
            commands = []
            reused = lt.run_stage(stage, 42, self.request, commands)
            self.assertEqual(reused, self.payload)
            self.assertEqual(commands, [])
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            stale = copy.deepcopy(self.payload)
            stale['source_sha256'] = '9' * 64
            (stage / 'result-42.json').write_text(json.dumps(stale),
                                                  encoding='utf-8')
            commands = []
            with self.assertRaises(RuntimeError):
                lt.run_stage(stage, 42, self.request, commands)
            self.assertEqual(commands, [])

    def test_conflicting_cached_request_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'request-42.json'
            lt.ensure_request_file(path, self.request)
            before = path.read_bytes()
            changed = copy.deepcopy(self.request)
            changed['source_sha256'] = '1' * 64
            with self.assertRaises(RuntimeError):
                lt.ensure_request_file(path, changed)
            self.assertEqual(path.read_bytes(), before)



MODEL_FILES = {
    'config.json': b'{"model_type": "qwen3"}',
    'tokenizer.json': b'{}',
    'tokenizer_config.json': b'{}',
    'model.safetensors.index.json': b'{"weight_map": {}}',
    'model-00001-of-00003.safetensors': b'weight-one',
    'model-00002-of-00003.safetensors': b'weight-two',
    'model-00003-of-00003.safetensors': b'weight-three',
    'LICENSE': b'Apache-2.0',
    'README.md': b'model card',
    'vocab.json': b'{}',
}


def write_model_manifest(root, *, revision=None, snapshot_value=None,
                         license_url=None, files=None, missing=()):
    root = Path(root)
    snapshot = root / 'snapshot'
    snapshot.mkdir(parents=True, exist_ok=True)
    for name, content in MODEL_FILES.items():
        if name not in missing:
            (snapshot / name).write_bytes(content)
    if files is None:
        files = {name: {'sha256': hashlib.sha256(content).hexdigest(),
                        'bytes': len(content), 'git_blob_sha1': '0' * 40}
                 for name, content in MODEL_FILES.items()}
    payload = {
        'schema_version': 1,
        'kind': 'local-teacher-model-manifest',
        'model': lt.MODEL,
        'revision': lt.REVISION if revision is None else revision,
        'license': lt.LICENSE,
        'license_url': lt.LICENSE_URL if license_url is None else license_url,
        'snapshot_path': str(snapshot) if snapshot_value is None else snapshot_value,
        'files': files,
        'git_blob_sha1': '0' * 40,
    }
    path = root / 'manifest.json'
    path.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding='utf-8')
    return path


class ModelManifestTests(unittest.TestCase):

    def test_tampered_or_missing_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_model_manifest(directory)
            config = Path(directory) / 'snapshot' / 'config.json'
            config.write_bytes(b'X' * len(MODEL_FILES['config.json']))
            with self.assertRaises(ValueError):
                lt.verify_model_manifest(path)
        with tempfile.TemporaryDirectory() as directory:
            path = write_model_manifest(directory, missing=('vocab.json',))
            with self.assertRaises(ValueError):
                lt.verify_model_manifest(path)
        with tempfile.TemporaryDirectory() as directory:
            path = write_model_manifest(directory)
            shard = Path(directory) / 'snapshot' / 'model-00001-of-00003.safetensors'
            shard.write_bytes(shard.read_bytes() + b'extra')
            with self.assertRaises(ValueError):
                lt.verify_model_manifest(path)

    def test_bad_identity_snapshot_license_or_shard_count_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = {}
            revision_root = root / 'revision'
            revision_root.mkdir()
            cases['revision'] = write_model_manifest(revision_root,
                                                     revision='0' * 40)
            snapshot_root = root / 'snapshot-case'
            snapshot_root.mkdir()
            cases['snapshot'] = write_model_manifest(snapshot_root,
                                                     snapshot_value='snapshot')
            license_root = root / 'license'
            license_root.mkdir()
            cases['license'] = write_model_manifest(
                license_root, license_url='http://example.invalid/LICENSE')
            shards_root = root / 'shards'
            shards_root.mkdir()
            files = {name: {'sha256': hashlib.sha256(content).hexdigest(),
                            'bytes': len(content)}
                     for name, content in MODEL_FILES.items()
                     if name != 'model-00003-of-00003.safetensors'}
            cases['shards'] = write_model_manifest(shards_root, files=files)
            for name, path in cases.items():
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        lt.verify_model_manifest(path)

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_model_manifest(directory)
            payload = json.loads(path.read_text(encoding='utf-8'))
            payload['files']['../escape'] = {'sha256': 'a' * 64, 'bytes': 1}
            path.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaises(ValueError):
                lt.verify_model_manifest(path)

    def test_hugging_face_symlink_snapshot_file_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / 'blob.bin'
            outside.write_bytes(b'linked bytes')
            path = write_model_manifest(root)
            snapshot = root / 'snapshot'
            (snapshot / 'linked.bin').symlink_to(outside)
            payload = json.loads(path.read_text(encoding='utf-8'))
            payload['files']['linked.bin'] = {
                'sha256': hashlib.sha256(b'linked bytes').hexdigest(),
                'bytes': len(b'linked bytes')}
            path.write_text(json.dumps(payload), encoding='utf-8')
            identity = lt.verify_model_manifest(path)
            self.assertIn('linked.bin', identity['files'])


class SourceAndSeedTests(unittest.TestCase):
    def test_run_refuses_existing_receipt_before_reading_the_model(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'receipt.json'
            out.write_text('existing\n', encoding='utf-8')
            before = out.read_bytes()
            with self.assertRaises(FileExistsError):
                lt.run(seeds=(42,), mode='rated',
                       model_manifest=Path('/missing/model-manifest.json'),
                       out=out)
            self.assertEqual(out.read_bytes(), before)


    def test_parse_seeds_scope(self):
        self.assertEqual(lt.parse_seeds('full'), tuple(range(42, 62)))
        self.assertEqual(lt.parse_seeds('43,42'), (42, 43))
        for value in ('', '41', '62', '42,42', '42,,43', 'nope'):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    lt.parse_seeds(value)

    def test_stale_title_vector_row_order_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vectors.npz'
            np.savez(path, ids=np.asarray(['b', 'a']),
                     vectors=np.asarray([[1.0, 0.0], [0.0, 1.0]],
                                        dtype=np.float32))
            with self.assertRaises(ValueError):
                lt.load_title_vectors(path, ['a', 'b'])
            aligned = lt.load_title_vectors(path, ['b', 'a'])
            self.assertEqual(aligned.shape, (2, 2))


if __name__ == '__main__':
    unittest.main()
