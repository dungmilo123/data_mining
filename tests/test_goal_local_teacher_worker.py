"""CPU contract tests for the fully local Qwen3 rating teacher worker.

These tests never import torch/transformers, touch CUDA, load a model, download
weights or read the original train CSV.  They exercise the exact request schema,
fit-only leakage/group/reference/neutral-control rejection, aggregate prediction
validation, prompt JSON structure, local manifest identity/size verification and
the resumable per-query cache's stale/corrupt entry handling.
"""
import copy
import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'local_teacher_worker', ROOT / 'runtimes/local_teacher/teacher_worker.py')
WORKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKER)

SOURCE = 'a' * 64
MANIFEST_DIGEST = 'b' * 64
# Eleven sole-member groups plus the two-ID shared group: exactly twelve
# distinct reference groups, plus two unused fitting groups.
FIT_SPEC = (
    ('f01', 'Alpha Retrieval', 1),
    ('f02', 'Beta Ranking', 2),
    ('f03', 'Gamma Selection', 3),
    ('f04', 'Delta Coverage', 4),
    ('f05', 'Epsilon Metrics', 5),
    ('f06', 'Zeta Evaluation', 2),
    ('f07', 'Eta Calibration', 4),
    ('f08', 'Theta Population', 1),
    ('f09', 'Iota Protocol', 3),
    ('f10', 'Kappa Baseline', 5),
    ('f11', 'Lambda Ablation', 2),
    ('dup-a', 'Shared Topic', 4),
    ('dup-b', 'SHARED TOPIC.', 1),
    ('f12', 'Unused Reference', 3),
    ('f13', 'Spare Reference', 5),
)
VALID_REFERENCES = ['f01', 'f02', 'f03', 'f04', 'f05', 'f06', 'f07', 'f08',
                    'f09', 'f10', 'f11', 'dup-a']
VALID_LOGITS = [0.75, -0.5, 1.25, 0.0, -1.0]


def softmax(values):
    maximum = max(values)
    exponentials = [math.exp(value - maximum) for value in values]
    total = math.fsum(exponentials)
    return [value / total for value in exponentials]


def prediction_row(query, logits=None, digit_mass=0.25, tokens=128):
    logits = list(VALID_LOGITS if logits is None else logits)
    return {
        'id': query['id'],
        'references': list(query['references']),
        'class_logits': logits,
        'class_probs': softmax(logits),
        'digit_mass': digit_mass,
        'tokens': tokens,
    }


def fit_rows(neutral=False):
    rows = []
    for pid, title, label in FIT_SPEC:
        rows.append({
            'id': pid,
            'title': title,
            'group': WORKER.normalize_title(title),
            'label': WORKER.NEUTRAL_LABEL if neutral else label,
        })
    return rows


def query_row(qid, title, references=None):
    return {
        'id': qid,
        'title': title,
        'group': WORKER.normalize_title(title),
        'references': list(VALID_REFERENCES if references is None else references),
    }


class RequestFixture:
    """A valid one-fold inner request backed by a temporary path only."""

    def __init__(self, directory, mode='rated', neutral=False):
        self.directory = Path(directory)
        self.manifest = self.directory / 'model-manifest.json'
        self.manifest.write_text('{"placeholder": true}\n', encoding='utf-8')
        self.request = {
            'schema_version': 1,
            'kind': WORKER.REQUEST_KIND,
            'source_sha256': SOURCE,
            'protocol_digest': WORKER.PROTOCOL_DIGEST,
            'fold_seed': 42,
            'stage': 'inner',
            'mode': mode,
            'model_manifest': str(self.manifest),
            'model_manifest_sha256': MANIFEST_DIGEST,
            'fit': fit_rows(neutral=neutral or mode == 'neutral'),
            'queries': [
                query_row('q-alpha', 'Query Alpha'),
                query_row('q-beta', 'Query Beta',
                          list(reversed(VALID_REFERENCES))),
            ],
            'hyper': {
                'references': 12,
                'max_length': 2048,
                'memory_fraction': 0.6,
                'seed': 20261030,
            },
        }

    def copy(self):
        return copy.deepcopy(self.request)


class FixtureCase(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.fixture = RequestFixture(self.directory.name)
        self.request = self.fixture.request




class RequestValidationTests(FixtureCase):
    def assert_rejected(self, mutate):
        request = copy.deepcopy(self.request)
        mutate(request)
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)


    def test_exact_top_level_schema_is_required(self):
        self.assert_rejected(lambda request: request.update({'labels': {}}))
        self.assert_rejected(lambda request: request.pop('fit'))
        self.assert_rejected(lambda request: request.update({'digest': 'c' * 64}))
        self.assert_rejected(lambda request: request.update({'folds': []}))

    def test_request_header_fields_are_bound(self):
        self.assert_rejected(lambda request: request.__setitem__(
            'schema_version', True))
        self.assert_rejected(lambda request: request.__setitem__(
            'kind', 'local-rating-teacher-predictions'))
        self.assert_rejected(lambda request: request.__setitem__(
            'source_sha256', SOURCE.upper()))
        self.assert_rejected(lambda request: request.__setitem__(
            'source_sha256', 'a' * 63))
        self.assert_rejected(lambda request: request.__setitem__(
            'protocol_digest', '0' * 64))
        for seed in (41, 62, True, 42.0, '42'):
            with self.subTest(fold_seed=seed):
                self.assert_rejected(lambda request, seed=seed: request.__setitem__(
                    'fold_seed', seed))
        for stage in ('outer', 'INNER', None):
            with self.subTest(stage=stage):
                self.assert_rejected(lambda request, stage=stage: request.__setitem__(
                    'stage', stage))
        for mode in ('fixed-origin', 'RATED', None):
            with self.subTest(mode=mode):
                self.assert_rejected(lambda request, mode=mode: request.__setitem__(
                    'mode', mode))

    def test_model_manifest_path_and_digest_are_absolute_hex_bindings(self):
        self.assert_rejected(lambda request: request.__setitem__(
            'model_manifest', 'relative/manifest.json'))
        self.assert_rejected(lambda request: request.__setitem__(
            'model_manifest_sha256', 'B' * 64))
        self.assert_rejected(lambda request: request.__setitem__(
            'model_manifest_sha256', 'b' * 63))

    def test_hyper_schema_is_fixed_and_resource_capped(self):
        self.assert_rejected(lambda request: request['hyper'].__setitem__(
            'references', 11))
        self.assert_rejected(lambda request: request['hyper'].__setitem__(
            'max_length', 2047))
        self.assert_rejected(lambda request: request['hyper'].__setitem__(
            'memory_fraction', 0.61))
        self.assert_rejected(lambda request: request['hyper'].__setitem__(
            'memory_fraction', 0.0))
        self.assert_rejected(lambda request: request['hyper'].__setitem__(
            'memory_fraction', math.nan))
        self.assert_rejected(lambda request: request['hyper'].__setitem__(
            'seed', True))
        self.assert_rejected(lambda request: request['hyper'].__setitem__(
            'seed', 20261031))
        self.assert_rejected(lambda request: request['hyper'].__setitem__(
            'extra', 1))
        accepted = copy.deepcopy(self.request)
        accepted['hyper']['memory_fraction'] = 0.5
        WORKER.validate_request(accepted)

    def test_fit_ids_titles_labels_groups_are_strict(self):
        for label in (0, 6, True, 2.0, '3', None):
            with self.subTest(label=label):
                self.assert_rejected(lambda request, label=label:
                                     request['fit'][0].__setitem__('label', label))
        self.assert_rejected(lambda request: request['fit'][0].__setitem__(
            'id', 'f02'))
        self.assert_rejected(lambda request: request['fit'][0].__setitem__(
            'id', ''))
        self.assert_rejected(lambda request: request['fit'][0].__setitem__(
            'title', '   '))
        self.assert_rejected(lambda request: request['fit'][0].__setitem__(
            'group', 'Alpha Retrieval'))
        self.assert_rejected(lambda request: request['fit'][0].__setitem__(
            'label', 3) or request['fit'][0].__setitem__('gain', 1))
        self.assert_rejected(lambda request: request.__setitem__('fit', []))
        self.assert_rejected(lambda request: request.__setitem__('fit', {}))
        # Fit title groups may repeat: dup-a/dup-b are already one group.
        WORKER.validate_request(self.request)

    def test_query_schema_rejects_labels_gains_and_duplicate_ids(self):
        self.assert_rejected(lambda request: request['queries'][0].__setitem__(
            'label', 4))
        self.assert_rejected(lambda request: request['queries'][0].__setitem__(
            'gain', 0.5))
        self.assert_rejected(lambda request: request['queries'][0].__setitem__(
            'references', []) or request['queries'][0].__setitem__(
                'extra', 1))
        self.assert_rejected(lambda request: request['queries'][1].__setitem__(
            'id', 'q-alpha'))
        self.assert_rejected(lambda request: request['queries'][0].__setitem__(
            'id', 'f01'))
        self.assert_rejected(lambda request: request.__setitem__('queries', []))
        self.assert_rejected(lambda request: request['queries'][0].__setitem__(
            'title', '\t'))

    def test_fit_query_id_and_normalized_title_group_intersections_are_rejected(self):
        # Query title canonicalizes to a fitting group even though the exact
        # title spelling differs from the fit row.
        self.assert_rejected(lambda request: request['queries'][0].update(
            {'title': 'ALPHA RETRIEVAL.', 'group': 'alpha retrieval'}))
        # Repeating query groups among queries remains allowed.
        request = copy.deepcopy(self.request)
        request['queries'][1]['title'] = 'QUERY ALPHA.'
        request['queries'][1]['group'] = 'query alpha'
        WORKER.validate_request(request)

    def test_references_must_be_twelve_unique_fitting_canonical_groups(self):
        self.assert_rejected(lambda request: request['queries'][0].__setitem__(
            'references', VALID_REFERENCES[:11]))
        self.assert_rejected(lambda request: request['queries'][0].__setitem__(
            'references', VALID_REFERENCES + ['f12']))
        self.assert_rejected(lambda request: request['queries'][0].__setitem__(
            'references', VALID_REFERENCES[:11] + ['f01']))
        self.assert_rejected(lambda request: request['queries'][0].__setitem__(
            'references', VALID_REFERENCES[:11] + ['not-fitting']))
        # Two IDs from the same normalized-title group.
        duplicate_group = ['dup-a', 'dup-b'] + VALID_REFERENCES[:10]
        self.assert_rejected(lambda request: request['queries'][0].__setitem__(
            'references', duplicate_group))
        # A single non-canonical min-lex representative of a unique group.
        noncanonical = VALID_REFERENCES[:11] + ['dup-b']
        self.assert_rejected(lambda request: request['queries'][0].__setitem__(
            'references', noncanonical))
        canonical = VALID_REFERENCES[:11] + ['dup-a']
        request = copy.deepcopy(self.request)
        request['queries'][0]['references'] = canonical
        WORKER.validate_request(request)

    def test_neutral_mode_requires_the_explicit_all_three_control_labels(self):
        neutral = RequestFixture(self.directory.name, mode='neutral')
        WORKER.validate_request(neutral.request)
        all_three = {row['id']: 3 for row in neutral.request['fit']}
        self.assertEqual({row['label'] for row in neutral.request['fit']}, {3})
        broken = neutral.copy()
        broken['fit'][0]['label'] = 2
        with self.assertRaises(ValueError):
            WORKER.validate_request(broken)
        # A rated request may legitimately contain any labels in 1..5.
        rated = RequestFixture(self.directory.name, mode='rated')
        self.assertEqual(all_three, {row['id']: row['label']
                                     for row in fit_rows(neutral=True)})
        WORKER.validate_request(rated.request)


class PredictionValidationTests(FixtureCase):
    def payload(self, rows=None):
        rows = ([prediction_row(query) for query in self.request['queries']]
                if rows is None else rows)
        return WORKER.predictions_payload(
            self.request, rows,
            {'runtime_seconds': 1.0, 'gpu_peak_allocated_bytes': 2})

    def assert_payload_rejected(self, payload):
        with self.assertRaises(ValueError):
            WORKER.validate_predictions(payload, self.request)

    def test_valid_payload_is_accepted_and_order_is_enforced(self):
        payload = self.payload()
        self.assertTrue(WORKER.validate_predictions(payload, self.request))
        payload['extra_resource_field'] = 1
        self.assertTrue(WORKER.validate_predictions(payload, self.request))
        reversed_rows = list(reversed(payload['rows']))
        self.assert_payload_rejected(self.payload(reversed_rows))

    def test_top_level_bindings_are_required(self):
        mutations = (
            ('schema_version', 2), ('kind', 'other'),
            ('request_sha256', 'c' * 64), ('source_sha256', 'c' * 64),
            ('model_manifest_sha256', 'c' * 64), ('fold_seed', 43),
            ('stage', 'full'), ('mode', 'neutral'),
        )
        for key, value in mutations:
            with self.subTest(key=key):
                payload = self.payload()
                payload[key] = value
                self.assert_payload_rejected(payload)
        for key in ('request_sha256', 'source_sha256',
                    'model_manifest_sha256', 'fold_seed', 'stage', 'mode',
                    'rows', 'resources', 'kind'):
            with self.subTest(missing=key):
                payload = self.payload()
                del payload[key]
                self.assert_payload_rejected(payload)
        payload = self.payload()
        payload['resources'] = []
        self.assert_payload_rejected(payload)

    def test_row_ids_references_and_count_are_exact(self):
        payload = self.payload()
        payload['rows'][0]['id'] = 'q-beta'
        self.assert_payload_rejected(payload)
        payload = self.payload()
        payload['rows'][0]['references'] = list(reversed(VALID_REFERENCES))
        self.assert_payload_rejected(payload)
        payload = self.payload()
        payload['rows'].pop()
        self.assert_payload_rejected(payload)
        payload = self.payload()
        payload['rows'][0]['extra'] = 1
        self.assert_payload_rejected(payload)

    def test_class_logits_and_probabilities_are_finite_five_class_softmax(self):
        mutations = (
            ('short', [0.0] * 4),
            ('long', [0.0] * 6),
            ('nan', [0.0, math.nan, 0.0, 0.0, 0.0]),
            ('inf', [0.0, math.inf, 0.0, 0.0, 0.0]),
            ('bool', [True, 0.0, 0.0, 0.0, 0.0]),
            ('string', ['0', 0.0, 0.0, 0.0, 0.0]),
        )
        for name, logits in mutations:
            with self.subTest(logits=name):
                row = prediction_row(self.request['queries'][0])
                row['class_logits'] = logits
                self.assert_payload_rejected(self.payload([row]))

    def test_probability_normalization_and_logit_consistency_are_enforced(self):
        for name, probabilities in (
                ('sum', [0.2] * 4 + [0.3]),
                ('negative', [-0.1, 0.3, 0.3, 0.3, 0.2]),
                ('above-one', [1.1, 0.0, 0.0, 0.0, 0.0]),
                ('inconsistent', [0.4, 0.3, 0.2, 0.1, 0.0])):
            with self.subTest(probabilities=name):
                row = prediction_row(self.request['queries'][0])
                row['class_probs'] = probabilities
                self.assert_payload_rejected(self.payload([row]))
        row = prediction_row(self.request['queries'][0])
        row['class_probs'] = [0.2] * 5
        row['class_logits'] = [0.0] * 5
        self.assertTrue(WORKER.validate_row(
            row, self.request, self.request['queries'][0]))

    def test_digit_mass_and_token_counts_are_bounded(self):
        for mass in (-0.01, 1.01, math.nan, math.inf, True, '0.5'):
            with self.subTest(digit_mass=mass):
                row = prediction_row(self.request['queries'][0],
                                     digit_mass=mass)
                self.assert_payload_rejected(self.payload([row]))
        for tokens in (0, 2049, True, 128.0, '128'):
            with self.subTest(tokens=tokens):
                row = prediction_row(self.request['queries'][0], tokens=tokens)
                self.assert_payload_rejected(self.payload([row]))
        row = prediction_row(self.request['queries'][0], tokens=2048)
        self.assertTrue(WORKER.validate_row(
            row, self.request, self.request['queries'][0]))


class PromptTests(FixtureCase):
    def test_user_payload_contains_only_ordered_titles_ratings_and_query(self):
        fit = WORKER.fit_index(self.request)
        query = self.request['queries'][0]
        payload = WORKER.user_payload(query, fit)
        self.assertEqual(set(payload), {'rated_references', 'query_title'})
        for entry in payload['rated_references']:
            self.assertEqual(set(entry), {'title', 'rating'})
        serialized = json.dumps(payload)
        for identifier in ('f01', 'dup-a', 'q-alpha'):
            self.assertNotIn(identifier, serialized)


    def test_unknown_reference_is_rejected(self):
        fit = WORKER.fit_index(self.request)
        query = copy.deepcopy(self.request['queries'][0])
        query['references'][0] = 'missing'
        with self.assertRaises(ValueError):
            WORKER.user_payload(query, fit)

    def test_five_digit_classes_must_be_five_distinct_single_tokens(self):
        class Tokenizer:
            vocab_size = 100

            def __init__(self, mapping):
                self.mapping = mapping

            def encode(self, text, add_special_tokens=False):
                return self.mapping[text]

        good = Tokenizer({digit: [index] for index, digit in
                          enumerate(('1', '2', '3', '4', '5'), start=10)})
        self.assertEqual(WORKER.class_token_ids(good), (10, 11, 12, 13, 14))
        with self.assertRaises(ValueError):
            WORKER.class_token_ids(Tokenizer({
                '1': [1, 2], '2': [2], '3': [3], '4': [4], '5': [5]}))
        with self.assertRaises(ValueError):
            WORKER.class_token_ids(Tokenizer({
                '1': [1], '2': [1], '3': [3], '4': [4], '5': [5]}))
        with self.assertRaises(ValueError):
            WORKER.class_token_ids(Tokenizer({
                '1': [1], '2': [2], '3': [3], '4': [4], '5': [100]}))


def write_snapshot(directory, weights=('model-00001-of-00003.safetensors',
                                       'model-00002-of-00003.safetensors',
                                       'model-00003-of-00003.safetensors')):
    snapshot = Path(directory) / 'snapshot'
    snapshot.mkdir()
    contents = {
        'config.json': b'{"model_type":"qwen3"}\n',
        'tokenizer.json': b'{"version":"1.0"}\n',
        'tokenizer_config.json': b'{"chat_template":"x"}\n',
        'LICENSE': b'Apache License 2.0\n',
        'README.md': b'pinned model card\n',
    }
    for name in weights:
        contents[name] = f'weights for {name}\n'.encode('utf-8')
    contents['model.safetensors.index.json'] = json.dumps({
        'metadata': {},
        'weight_map': {f'layer.{position}': name
                       for position, name in enumerate(weights)},
    }).encode('utf-8')
    files = {}
    for name, payload in contents.items():
        (snapshot / name).write_bytes(payload)
        files[name] = {'sha256': hashlib.sha256(payload).hexdigest(),
                       'bytes': len(payload), 'git_blob_sha1': '0' * 40}
    manifest = {
        'schema_version': 1,
        'kind': WORKER.MODEL_MANIFEST_KIND,
        'model': WORKER.MODEL,
        'revision': WORKER.REVISION,
        'license': WORKER.LICENSE,
        'license_url': ('https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/'
                        'raw/' + WORKER.REVISION + '/LICENSE'),
        'snapshot_path': str(snapshot.resolve()),
        'files': files,
        'downloader': {'provenance': 'synthetic-test-fixture'},
    }
    manifest_path = Path(directory) / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    return snapshot, manifest_path, manifest


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.snapshot, self.path, self.manifest = write_snapshot(
            self.directory.name)
        self.request = RequestFixture(self.directory.name).request
        self.request['model_manifest'] = str(self.path)
        self.request['model_manifest_sha256'] = hashlib.sha256(
            self.path.read_bytes()).hexdigest()


    def test_manifest_digest_identity_and_license_are_pinned(self):
        request = copy.deepcopy(self.request)
        request['model_manifest_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            WORKER.load_manifest(request)
        for mutate in (
                lambda payload: payload.__setitem__('model', 'other/model'),
                lambda payload: payload.__setitem__('revision', 'main'),
                lambda payload: payload.__setitem__('license', 'MIT'),
                lambda payload: payload.__setitem__('kind', 'other'),
                lambda payload: payload.__setitem__('schema_version', 2),
                lambda payload: payload.pop('license_url')):
            with self.subTest(mutate=mutate):
                payload = copy.deepcopy(self.manifest)
                mutate(payload)
                with self.assertRaises(ValueError):
                    WORKER.validate_manifest(payload)

    def test_snapshot_paths_and_declared_file_names_are_safe(self):
        payload = copy.deepcopy(self.manifest)
        payload['snapshot_path'] = 'relative/snapshot'
        with self.assertRaises(ValueError):
            WORKER.validate_manifest(payload)
        payload = copy.deepcopy(self.manifest)
        payload['files']['../escape.safetensors'] = {
            'sha256': '0' * 64, 'bytes': 1}
        with self.assertRaises(ValueError):
            WORKER.validate_manifest(payload)
        payload = copy.deepcopy(self.manifest)
        payload['files']['config.json']['bytes'] = -1
        with self.assertRaises(ValueError):
            WORKER.validate_manifest(payload)
        payload = copy.deepcopy(self.manifest)
        del payload['files']['README.md']
        with self.assertRaises(ValueError):
            WORKER.validate_manifest(payload)

    def test_missing_or_resized_files_are_rejected_and_hashes_are_optional(self):
        verified = WORKER.load_manifest(self.request)
        (self.snapshot / 'README.md').unlink()
        with self.assertRaises(ValueError):
            WORKER.verify_manifest_files(verified)
        (self.snapshot / 'README.md').write_bytes(b'pinned model card\n')
        payload = WORKER.load_manifest(self.request)
        with (self.snapshot / 'config.json').open('ab') as stream:
            stream.write(b'x')
        with self.assertRaises(ValueError):
            WORKER.verify_manifest_files(payload)
        # Restore the declared size but not the declared hash: the cheap size
        # check passes while the optional full hash check must catch tampering.
        payload = WORKER.load_manifest(self.request)
        (self.snapshot / 'config.json').write_bytes(b'{"model_type":"qwen3"}\n')
        WORKER.verify_manifest_files(payload)
        (self.snapshot / 'config.json').write_bytes(b'{"model_type":"qwen2"}\n')
        WORKER.verify_manifest_files(payload)
        with self.assertRaises(ValueError):
            WORKER.verify_manifest_files(payload, verify_hashes=True)

    def test_index_must_map_exactly_the_declared_weight_shards(self):
        index_path = self.snapshot / 'model.safetensors.index.json'
        replacement = json.dumps({
            'weight_map': {'layer.0': 'model-00001-of-00003.safetensors'}}
        ).encode('utf-8')
        index_path.write_bytes(replacement)
        payload = copy.deepcopy(self.manifest)
        payload['files']['model.safetensors.index.json'] = {
            'sha256': hashlib.sha256(replacement).hexdigest(),
            'bytes': len(replacement),
        }
        self.path.write_text(json.dumps(payload), encoding='utf-8')
        self.request['model_manifest_sha256'] = hashlib.sha256(
            self.path.read_bytes()).hexdigest()
        verified = WORKER.load_manifest(self.request)
        with self.assertRaises(ValueError):
            WORKER.verify_manifest_files(verified)


class CacheTests(FixtureCase):
    def setUp(self):
        super().setUp()
        self.cache = Path(self.directory.name) / 'cache'
        self.cache.mkdir()

    def predictor(self, calls, logits=None):
        def predict(query):
            calls.append(query['id'])
            return prediction_row(query, logits=logits)
        return predict

    def test_first_run_computes_and_second_run_resumes_without_predicting(self):
        calls = []
        rows, stats = WORKER.run_request(
            self.request, self.cache, self.predictor(calls))
        self.assertEqual(calls, ['q-alpha', 'q-beta'])
        self.assertEqual(stats, {'cached': 0, 'computed': 2})
        self.assertEqual([row['id'] for row in rows], ['q-alpha', 'q-beta'])
        request_sha = WORKER.request_digest(self.request)
        for query in self.request['queries']:
            path = WORKER.query_cache_path(self.cache, request_sha, query)
            self.assertTrue(path.is_file())
            self.assertIn(request_sha, str(path))
            self.assertNotIn(query['id'], str(path))
            cached = WORKER.load_json_file(path)
            self.assertEqual(cached['request_sha256'], request_sha)
            self.assertEqual(cached['query_sha256'],
                             WORKER.query_digest(request_sha, query))
            self.assertEqual(cached['model'],
                             {'model': WORKER.MODEL,
                              'revision': WORKER.REVISION})
        def refuse(query):
            raise AssertionError(f'unexpected recomputation of {query["id"]}')

        resumed, resumed_stats = WORKER.run_request(
            self.request, self.cache, refuse)
        self.assertEqual(resumed_stats, {'cached': 2, 'computed': 0})
        self.assertEqual(resumed, rows)
        self.assertTrue(WORKER.validate_predictions(
            WORKER.predictions_payload(self.request, resumed, {}),
            self.request))

    def test_tampered_probabilities_discard_only_that_entry(self):
        calls = []
        WORKER.run_request(self.request, self.cache, self.predictor(calls))
        request_sha = WORKER.request_digest(self.request)
        target = self.request['queries'][1]
        path = WORKER.query_cache_path(self.cache, request_sha, target)
        payload = WORKER.load_json_file(path)
        payload['row']['class_probs'] = [1.0, 0.0, 0.0, 0.0, 0.0]
        path.write_text(json.dumps(payload), encoding='utf-8')
        calls.clear()
        rows, stats = WORKER.run_request(
            self.request, self.cache, self.predictor(calls))
        self.assertEqual(calls, ['q-beta'])
        self.assertEqual(stats, {'cached': 1, 'computed': 1})
        self.assertEqual(rows[1]['class_probs'], softmax(VALID_LOGITS))
        repaired = WORKER.load_json_file(path)
        self.assertTrue(WORKER.validate_predictions(
            WORKER.predictions_payload(self.request, rows, {}), self.request))
        self.assertEqual(repaired['row'], rows[1])

    def test_stale_request_source_model_and_query_bindings_are_discarded(self):
        mutations = (
            ('request_sha256', 'c' * 64),
            ('source_sha256', 'c' * 64),
            ('model_manifest_sha256', 'c' * 64),
            ('fold_seed', 43),
            ('stage', 'full'),
            ('mode', 'neutral'),
        )
        for key, value in mutations:
            with self.subTest(key=key):
                calls = []
                WORKER.run_request(self.request, self.cache,
                                   self.predictor(calls))
                request_sha = WORKER.request_digest(self.request)
                path = WORKER.query_cache_path(
                    self.cache, request_sha, self.request['queries'][0])
                payload = WORKER.load_json_file(path)
                payload[key] = value
                path.write_text(json.dumps(payload), encoding='utf-8')
                calls.clear()
                WORKER.run_request(self.request, self.cache,
                                   self.predictor(calls))
                self.assertEqual(calls, ['q-alpha'])
                repaired = WORKER.load_json_file(path)
                expected = (request_sha if key == 'request_sha256'
                            else self.request[key])
                self.assertEqual(repaired[key], expected)

    def test_stale_query_content_and_model_identity_are_discarded(self):
        WORKER.run_request(self.request, self.cache, self.predictor([]))
        request_sha = WORKER.request_digest(self.request)
        query = self.request['queries'][0]
        path = WORKER.query_cache_path(self.cache, request_sha, query)
        payload = WORKER.load_json_file(path)
        payload['query']['title'] = 'A different query title'
        path.write_text(json.dumps(payload), encoding='utf-8')
        calls = []
        WORKER.run_request(self.request, self.cache, self.predictor(calls))
        self.assertEqual(calls, ['q-alpha'])

        payload = WORKER.load_json_file(path)
        payload['model']['revision'] = 'main'
        path.write_text(json.dumps(payload), encoding='utf-8')
        calls.clear()
        WORKER.run_request(self.request, self.cache, self.predictor(calls))
        self.assertEqual(calls, ['q-alpha'])

    def test_corrupt_json_and_nonfinite_cache_are_recomputed(self):
        WORKER.run_request(self.request, self.cache, self.predictor([]))
        request_sha = WORKER.request_digest(self.request)
        path = WORKER.query_cache_path(
            self.cache, request_sha, self.request['queries'][0])
        path.write_text('{not json', encoding='utf-8')
        calls = []
        WORKER.run_request(self.request, self.cache, self.predictor(calls))
        self.assertEqual(calls, ['q-alpha'])
        payload = WORKER.load_json_file(path)
        payload['row']['class_logits'] = [math.nan, 0.0, 0.0, 0.0, 0.0]
        path.write_text(json.dumps(payload, allow_nan=True), encoding='utf-8')
        calls.clear()
        WORKER.run_request(self.request, self.cache, self.predictor(calls))
        self.assertEqual(calls, ['q-alpha'])

    def test_invalid_cache_row_bounds_are_recomputed(self):
        WORKER.run_request(self.request, self.cache, self.predictor([]))
        request_sha = WORKER.request_digest(self.request)
        path = WORKER.query_cache_path(
            self.cache, request_sha, self.request['queries'][0])
        payload = WORKER.load_json_file(path)
        payload['row']['tokens'] = 0
        path.write_text(json.dumps(payload), encoding='utf-8')
        calls = []
        WORKER.run_request(self.request, self.cache, self.predictor(calls))
        self.assertEqual(calls, ['q-alpha'])

    def test_cache_is_bound_to_the_whole_request_and_fit_labels(self):
        first_calls = []
        WORKER.run_request(self.request, self.cache,
                           self.predictor(first_calls))
        changed = copy.deepcopy(self.request)
        changed['fit'][0]['label'] = 5
        first_sha = WORKER.request_digest(self.request)
        changed_sha = WORKER.request_digest(changed)
        self.assertNotEqual(first_sha, changed_sha)
        second_calls = []
        WORKER.run_request(changed, self.cache, self.predictor(second_calls))
        self.assertEqual(second_calls, ['q-alpha', 'q-beta'])
        for query in changed['queries']:
            self.assertNotEqual(
                WORKER.query_cache_path(self.cache, first_sha, query),
                WORKER.query_cache_path(self.cache, changed_sha, query))


class AggregateOutputTests(unittest.TestCase):
    def test_existing_aggregate_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'out.json'
            path.write_text('sentinel\n', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                WORKER.write_json_exclusive(path, {'new': True})
            self.assertEqual(path.read_text(encoding='utf-8'), 'sentinel\n')


    def test_cli_refuses_existing_output_before_reading_the_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / 'existing.json'
            out.write_text('sentinel\n', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                WORKER.main(['--request', str(root / 'missing-request.json'),
                             '--out', str(out),
                             '--cache-dir', str(root / 'cache')])
            self.assertEqual(out.read_text(encoding='utf-8'), 'sentinel\n')


if __name__ == '__main__':
    unittest.main()
