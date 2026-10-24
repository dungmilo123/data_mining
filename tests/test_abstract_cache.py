from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

from reading_priority.abstract_enrichment.cache import (
    AcquisitionCache, _feature_identity, _snapshot_provenance, acquire,
    adopt_verified_units, build_snapshot, freeze, load_snapshot, replay,
    unit_checksum)
from reading_priority.abstract_enrichment.config import load_config
from reading_priority.abstract_enrichment.io import read_json, write_json
from reading_priority.abstract_enrichment.matching import (
    build_query_plan, candidate_from_work, evaluate_candidates)
from reading_priority.abstract_enrichment.sources import (
    FixtureTransport, HttpResponse, OpenAlexAdapter, TransportError)
from reading_priority.splits import fingerprint
from tests.abstract_fixtures import (
    abstract_text, config_and_checksum, fake_work, prepared_references,
    response_unit)


def refs_for(config, references, ids):
    manifest = deepcopy(references['manifest'])
    papers = [item for item in manifest['papers'] if item['id'] in set(ids)]
    if len(papers) != len(ids):
        raise AssertionError('missing selected papers')
    manifest['papers'] = papers
    manifest['ordered_ids'] = sorted(item['id'] for item in papers)
    manifest['metadata_fingerprint'] = fingerprint([
        {key: item[key] for key in (
            'id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset',
            'metadata_fingerprint')} for item in papers])
    manifest['populations'] = {'subset': len(papers), 'labels_included': False}
    references = {
        'schema_version': 1,
        'kind': 'test subset',
        'config_sha256': references['config_sha256'],
        'lock_sha256': references.get('lock_sha256'),
        'protocol_version': references['protocol_version'],
        'policy_fingerprints': references['policy_fingerprints'],
        'manifest': manifest,
        'acquisition_plan': build_query_plan(manifest, config),
    }
    references['references_sha256'] = fingerprint(references)
    return references


def empty_body():
    return json.dumps({'meta': {'count': 0, 'per_page': 20, 'cost_usd': 0},
                       'results': []})


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def adapter(config, transport, clock=None):
    clock = clock or Clock()
    return OpenAlexAdapter(
        config, transport=transport, clock=clock, sleeper=clock.sleep,
        environ={}, utcnow=lambda: datetime(2026, 10, 24, tzinfo=timezone.utc))


def work_for(references, paper_id):
    paper = next(item for item in references['manifest']['papers']
                 if item['id'] == paper_id)
    return fake_work(paper)


class AcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = config_and_checksum()
        cls.references = prepared_references()

    def test_shared_doi_query_is_deduplicated_but_decisions_are_independent(self):
        references = refs_for(self.config, self.references, ['142', '33', '0'])
        plan = references['acquisition_plan']
        shared = [query for query in plan['queries'].values()
                  if query['route'] == 'doi' and len(query['paper_ids']) > 1]
        self.assertEqual(len(shared), 1)
        shared_url = shared[0]['url']
        work = work_for(references, '142')
        responses = {
            shared_url: {'status': 200, 'body': work},
        }
        transport = FixtureTransport({
            'responses': responses,
            'default': {'status': 404, 'body': {
                'meta': {'count': 0, 'per_page': 20, 'cost_usd': 0},
                'results': []}}})
        with tempfile.TemporaryDirectory() as temporary:
            result = acquire(self.config, references,
                             Path(temporary) / 'cache',
                             adapter(self.config, transport),
                             allow_partial_plan=True)
            duplicates = len(transport.calls) - len(set(transport.calls))
            self.assertEqual(duplicates, 1)
            self.assertEqual(transport.calls[0], shared_url)
            cache = AcquisitionCache(
                self.config, references, Path(temporary) / 'cache',
                adapter(self.config, FixtureTransport({'responses': {}})))
            units = cache.units
            key = shared[0]['query_key']
            self.assertIn(key, units)
            paper_110 = next(item for item in references['manifest']['papers']
                             if item['id'] == '142')
            paper_122 = next(item for item in references['manifest']['papers']
                             if item['id'] == '33')
            candidate = candidate_from_work(work)
            decision_110 = evaluate_candidates(
                paper_110, [candidate], [{'route': 'doi', 'status': 'ok',
                                         'truncated': False, 'count': 1}],
                self.config)
            decision_122 = evaluate_candidates(
                paper_122, [candidate], [{'route': 'doi', 'status': 'ok',
                                         'truncated': False, 'count': 1}],
                self.config)
            self.assertEqual(decision_110['match_status'], 'confirmed')
            self.assertNotEqual(decision_122['match_status'], 'confirmed')

    def test_unchanged_resume_makes_no_calls_and_corrupt_units_fail(self):
        references = refs_for(self.config, self.references, ['0'])
        transport = FixtureTransport({'default': {'status': 404,
                                                  'body': empty_body()}})
        with tempfile.TemporaryDirectory() as temporary:
            cache_dir = Path(temporary) / 'cache'
            acquire(self.config, references, cache_dir,
                    adapter(self.config, transport), allow_partial_plan=True)
            calls = len(transport.calls)
            self.assertGreater(calls, 0)
            again = FixtureTransport({'default': {'status': 404,
                                                  'body': empty_body()}})
            acquire(self.config, references, cache_dir,
                    adapter(self.config, again), allow_partial_plan=True)
            self.assertEqual(len(again.calls), 0)
            unit_path = sorted((cache_dir / 'responses').glob('*.json'))[0]
            document = read_json(unit_path)
            document['body_text'] += ' '
            write_json(unit_path, document)
            with self.assertRaises(Exception):
                AcquisitionCache(self.config, references, cache_dir,
                                 adapter(self.config,
                                         FixtureTransport({'responses': {}})))

    def test_retryable_failures_are_bounded_and_preserve_prior_units(self):
        references = refs_for(self.config, self.references, ['0'])
        key = references['acquisition_plan']['papers']['0']['routes'][1][
            'query_key']
        url = references['acquisition_plan']['queries'][key]['url']
        responses = [
            HttpResponse(500, {}, b'{}'),
            HttpResponse(503, {}, b'{}'),
            HttpResponse(200, {'content-type': 'application/json'},
                         empty_body().encode()),
        ]

        class SequenceTransport:
            def __init__(self):
                self.calls = []

            def get(self, url, headers, timeout):
                self.calls.append(url)
                if len(self.calls) <= 3:
                    return responses[len(self.calls) - 1]
                return HttpResponse(404, {}, empty_body().encode())

        transport = SequenceTransport()
        with tempfile.TemporaryDirectory() as temporary:
            result = acquire(self.config, references,
                             Path(temporary) / 'cache',
                             adapter(self.config, transport),
                             allow_partial_plan=True)
            self.assertGreaterEqual(len(transport.calls), 3)
            cache = AcquisitionCache(
                self.config, references, Path(temporary) / 'cache',
                adapter(self.config, FixtureTransport({'responses': {}})))
            self.assertIn(key, cache.units)
            retry_receipts = [receipt for receipt in cache.receipts
                              if receipt['outcome'] == 'retryable-failure']
            self.assertEqual(len(retry_receipts), 2)

    def test_long_retry_after_pauses_instead_of_retrying_early(self):
        references = refs_for(self.config, self.references, ['0'])
        key = references['acquisition_plan']['papers']['0']['routes'][1][
            'query_key']
        url = references['acquisition_plan']['queries'][key]['url']
        transport = FixtureTransport({'responses': {
            url: {'status': 429, 'headers': {'Retry-After': '120'},
                  'body': empty_body()}},
            'default': {'status': 404, 'body': empty_body()}})
        with tempfile.TemporaryDirectory() as temporary:
            result = acquire(self.config, references,
                             Path(temporary) / 'cache',
                             adapter(self.config, transport),
                             allow_partial_plan=True)
            self.assertEqual(result['paused_reason'],
                             'retry-after-exceeds-ordinary-delay')

    def test_access_denied_pauses_and_bad_request_fails(self):
        references = refs_for(self.config, self.references, ['0'])
        key = references['acquisition_plan']['papers']['0']['routes'][1][
            'query_key']
        url = references['acquisition_plan']['queries'][key]['url']
        transport = FixtureTransport({'responses': {
            url: {'status': 403, 'body': empty_body()}},
            'default': {'status': 404, 'body': empty_body()}})
        with tempfile.TemporaryDirectory() as temporary:
            result = acquire(self.config, references,
                             Path(temporary) / 'cache',
                             adapter(self.config, transport),
                             allow_partial_plan=True)
            self.assertEqual(result['paused_reason'], 'access-denied:403')
        transport = FixtureTransport({'responses': {
            url: {'status': 400, 'body': empty_body()}},
            'default': {'status': 404, 'body': empty_body()}})
        with tempfile.TemporaryDirectory() as temporary:
            result = acquire(self.config, references,
                             Path(temporary) / 'cache',
                             adapter(self.config, transport),
                             allow_partial_plan=True)
            self.assertIsNone(result['paused_reason'])
            cache = AcquisitionCache(
                self.config, references, Path(temporary) / 'cache',
                adapter(self.config, FixtureTransport({'responses': {}})))
            self.assertTrue(any(receipt['outcome'] == 'nonretryable-failure'
                                for receipt in cache.receipts))

    def test_source_allowance_exhaustion_pauses(self):
        references = refs_for(self.config, self.references, ['0'])
        key = references['acquisition_plan']['papers']['0']['routes'][1][
            'query_key']
        url = references['acquisition_plan']['queries'][key]['url']
        transport = FixtureTransport({'responses': {
            url: {'status': 200,
                  'headers': {'x-ratelimit-remaining-usd': '0'},
                  'body': empty_body()}},
            'default': {'status': 404, 'body': empty_body()}})
        with tempfile.TemporaryDirectory() as temporary:
            result = acquire(self.config, references,
                             Path(temporary) / 'cache',
                             adapter(self.config, transport),
                             allow_partial_plan=True)
            self.assertEqual(result['paused_reason'],
                             'source-daily-allowance-exhausted')


class AdoptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = config_and_checksum()
        cls.references = prepared_references()

    def test_adoption_preserves_unchanged_units_without_network(self):
        references = refs_for(self.config, self.references, ['0', '1'])
        transport = FixtureTransport({'default': {'status': 404,
                                                  'body': empty_body()}})
        with tempfile.TemporaryDirectory() as temporary:
            old = Path(temporary) / 'old'
            acquire(self.config, references, old,
                    adapter(self.config, transport), allow_partial_plan=True)
            old_units = sorted((old / 'responses').glob('*.json'))
            old_bytes = {path.name: path.read_bytes() for path in old_units}
            new_references = deepcopy(references)
            title_key = next(key for key, query in
                             new_references['acquisition_plan']['queries'].items()
                             if query['route'] == 'title-year')
            new_references['acquisition_plan']['queries'][title_key]['url'] += '&changed=1'
            new_references['references_sha256'] = fingerprint(
                {key: value for key, value in new_references.items()
                 if key != 'references_sha256'})
            adoption_transport = FixtureTransport({'responses': {}})
            adoption = adopt_verified_units(
                self.config, new_references, old, Path(temporary) / 'new',
                adapter(self.config, adoption_transport),
                allow_partial_plan=True)
            self.assertGreater(adoption['adopted_units'], 0)
            self.assertIn(title_key, adoption['skipped_query_keys'])
            self.assertEqual(len(adoption_transport.calls), 0)
            self.assertEqual(
                {path.name: path.read_bytes() for path in old_units},
                old_bytes)
            new_cache = AcquisitionCache(
                self.config, new_references, Path(temporary) / 'new',
                adapter(self.config, FixtureTransport({'responses': {}})))
            self.assertEqual(len(new_cache.units), adoption['adopted_units'])
            provenance = read_json(Path(temporary) / 'new/historical-adoption.json')
            self.assertEqual(provenance['old_units'], len(old_units))
            self.assertEqual(provenance['new_identity_sha256'],
                             new_cache.identity_sha)
            self.assertTrue(provenance['old_receipts'] > 0)

    def test_corrupt_old_unit_blocks_adoption(self):
        references = refs_for(self.config, self.references, ['0'])
        transport = FixtureTransport({'default': {'status': 404,
                                                  'body': empty_body()}})
        with tempfile.TemporaryDirectory() as temporary:
            old = Path(temporary) / 'old'
            acquire(self.config, references, old,
                    adapter(self.config, transport), allow_partial_plan=True)
            unit_path = sorted((old / 'responses').glob('*.json'))[0]
            unit = read_json(unit_path)
            unit['body_text'] += ' '
            write_json(unit_path, unit)
            with self.assertRaises(Exception):
                adopt_verified_units(
                    self.config, references, old, Path(temporary) / 'new',
                    adapter(self.config, FixtureTransport({'responses': {}})))


class SourceBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = config_and_checksum()
        cls.references = prepared_references()

    def test_source_remaining_allowance_blocks_next_paid_request(self):
        references = refs_for(self.config, self.references, ['0'])
        plan = references['acquisition_plan']
        paid_key = plan['papers']['0']['routes'][1]['query_key']
        paid_url = plan['queries'][paid_key]['url']
        transport = FixtureTransport({
            'responses': {paid_url: {
                'status': 200,
                'headers': {'x-ratelimit-remaining-usd': '0.0005',
                            'x-ratelimit-reset': '60'},
                'body': empty_body()}},
            'default': {'status': 404, 'body': empty_body()}})
        with tempfile.TemporaryDirectory() as temporary:
            result = acquire(self.config, references,
                             Path(temporary) / 'cache',
                             adapter(self.config, transport),
                             allow_partial_plan=True)
            self.assertEqual(result['paused_reason'],
                             'source-daily-allowance-exhausted')
            cache = AcquisitionCache(
                self.config, references, Path(temporary) / 'cache',
                adapter(self.config, FixtureTransport({'responses': {}})))
            self.assertEqual(cache.source_remaining_usd(), 0.0005)
            self.assertLessEqual(cache.source_reset_seconds(), 60)
            pauses = [receipt for receipt in cache.receipts
                      if receipt['outcome'] == 'budget-pause']
            self.assertTrue(pauses)

    def test_priority_keys_are_attempted_first(self):
        references = refs_for(self.config, self.references, ['0', '1'])
        plan = references['acquisition_plan']
        keys = [plan['papers'][paper]['routes'][1]['query_key']
                for paper in ('0', '1')]
        priority = [max(keys)]
        transport = FixtureTransport({'default': {'status': 404,
                                                  'body': empty_body()}})
        with tempfile.TemporaryDirectory() as temporary:
            acquire(self.config, references, Path(temporary) / 'cache',
                    adapter(self.config, transport), allow_partial_plan=True,
                    priority_keys=priority)
            self.assertEqual(transport.calls[0],
                             plan['queries'][priority[0]]['url'])


class FreezeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = config_and_checksum()
        cls.references = prepared_references()

    def test_partial_snapshot_has_explicit_deferred_states(self):
        with tempfile.TemporaryDirectory() as temporary:
            units = {}
            papers = self.references['manifest']['papers']
            key, unit = response_unit(self.config, self.references, '1000', 0,
                                      work=work_for(self.references, '1000'))
            units[key] = unit
            index = build_snapshot(
                self.config, self.references, units, [],
                Path(temporary) / 'snapshot')
            self.assertEqual(index['counts']['papers'], 3090)
            self.assertEqual(index['counts']['match_status']['deferred'], 3089)
            self.assertEqual(index['counts']['match_status']['confirmed'], 1)
            self.assertEqual(index['counts']['usable_abstracts'], 1)

    def test_snapshot_replay_preserves_identities_and_rejects_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            key, unit = response_unit(self.config, self.references, '1000', 0,
                                      work=work_for(self.references, '1000'))
            source = Path(temporary) / 'source/snapshot/index.json'
            index = build_snapshot(self.config, self.references, {key: unit}, [],
                                   source.parent)
            replayed = replay(self.config, source,
                              Path(temporary) / 'replay/snapshot/index.json')
            self.assertEqual(replayed['snapshot_provenance_identity'],
                             index['snapshot_provenance_identity'])
            self.assertEqual(replayed['feature_input_identity'],
                             index['feature_input_identity'])
            source_index = read_json(source)
            sidecars = (source.parent / 'papers.jsonl').read_text().splitlines()
            self.assertEqual(Path(temporary, 'replay/snapshot/papers.jsonl')
                             .read_text().splitlines(), sidecars)
            self.assertTrue(source_index['response_units'][0]['path'].startswith(
                'responses/'))

    def test_one_character_content_and_state_changes_invalidate_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            key, unit = response_unit(self.config, self.references, '1000', 0,
                                      work=work_for(self.references, '1000'))
            source = Path(temporary) / 'source/snapshot/index.json'
            index = build_snapshot(self.config, self.references, {key: unit}, [],
                                   source.parent)
            directory, snapshot, manifest, units, references, _ = load_snapshot(source)
            sidecars = [json.loads(line) for line in (
                directory / snapshot['papers_path']).read_text().splitlines()]
            original = _feature_identity(self.config, references, sidecars)
            changed = deepcopy(sidecars)
            for item in changed:
                if item['usable_abstract']:
                    item['abstract_text'] = item['abstract_text'] + 'X'
                    import hashlib
                    item['abstract_sha256'] = hashlib.sha256(
                        item['abstract_text'].encode()).hexdigest()
            mutated = _feature_identity(self.config, references, changed)
            self.assertNotEqual(mutated, original)
            state_changed = deepcopy(sidecars)
            for item in state_changed:
                if item['usable_abstract']:
                    item['usable_abstract'] = False
                    item['content_status'] = 'quarantined'
            self.assertNotEqual(
                _feature_identity(self.config, references, state_changed),
                original)


if __name__ == '__main__':
    unittest.main()
