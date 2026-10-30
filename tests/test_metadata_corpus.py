"""Focused no-network tests for the metadata-corpus consumer contract.

These tests exercise the validation surface that guards the corpus merge:
stale six-field identity, tampered abstract/source checksums, text reused under
a different normalized title, label-bearing accepted input, response-unit drift
and the strict two-source corroboration tier.  They deliberately do not test CLI
wiring, output copies or defaults.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import goal_metadata_acquire as acquire  # noqa: E402
import goal_metadata_corpus as corpus  # noqa: E402
from reading_priority.abstract_enrichment.abstracts import (  # noqa: E402
    exact_fingerprint, whitespace_fingerprint)
from reading_priority.abstract_enrichment.config import load_config  # noqa: E402

CONFIG, _ = load_config(ROOT / 'experiments/abstracts.json')


def paper(**overrides):
    value = {
        'id': '1',
        'title': 'A Study of Logic Programming Semantics',
        'venue': 'iclp',
        'year': 2021,
        'authors': 'Alice Smith, Bob Jones',
        'doi': '10.1000/xyz',
        'dataset': 'train',
    }
    value.update(overrides)
    return value


def abstract_text(prefix='alpha', tokens=40):
    return ' '.join(f'{prefix}{number}' for number in range(tokens))


def evidence():
    return {
        'eligible': True,
        'contradiction': False,
        'title_exact': True,
        'year_status': 'exact',
        'doi_conflict': False,
    }


def accepted_record(row, text):
    return {
        'schema_version': acquire.ACCEPTED_SCHEMA,
        'kind': 'label-free recovered abstract',
        'paper': dict(row),
        'source': {
            'source_id': 'semantic-scholar',
            'provider': 'Semantic Scholar Academic Graph API',
            'request_id': 'r1',
            'response_file': 'responses/r1.json',
            'response_checksum': 'a' * 64,
            'response_body_sha256': 'b' * 64,
            'url': 'https://www.semanticscholar.org/paper/example',
            'http_status': 200,
            'retrieved_at': '2026-10-29T20:00:00Z',
            'access_mode': 'anonymous',
            'lookup_kind': 's2-title-year',
            'lookup_value': 'query-hash',
            'query_meta': {'query': row['title'], 'year': row['year']},
        },
        'identity': {
            'match_status': 'confirmed',
            'confidence_class': 'confirmed-title-year-context',
            'evidence': evidence(),
            'strict_rules': ['normalized-title-and-year-per-abstract-match-v1'],
            'candidate': {
                'work_id': 'w1',
                'title': row['title'],
                'year': row['year'],
                'doi': None,
                'authors': [],
                'source_names': ['International Conference on Logic Programming'],
            },
        },
        'abstract': {
            'text': text,
            'sha256': exact_fingerprint(text),
            'whitespace_sha256': whitespace_fingerprint(text),
            'token_count': len(text.split()),
            'content_status': 'usable',
            'source_field': 'abstract',
            'reconstruction': {
                'reconstructor': 'provider-plain-text-v1',
                'status': 'plain-text',
            },
        },
        'license': {
            'attribution': 'Attribution to "Semantic Scholar" is required.',
            'abstract_rights': 'Abstract text rights are provider-specific.',
        },
        'recovered_utc': '2026-10-29T20:00:00Z',
    }


def cached_record(row, text):
    return {
        'id': row['id'],
        'dataset': row['dataset'],
        'title': row['title'],
        'venue': row['venue'],
        'year': row['year'],
        'authors': row['authors'],
        'doi': row['doi'],
        'abstract_text': text,
        'abstract_sha256': exact_fingerprint(text),
        'abstract_whitespace_sha256': whitespace_fingerprint(text),
        'abstract_token_count': len(text.split()),
        'match': {
            'match_status': 'confirmed',
            'confidence_class': 'confirmed-title-year-context',
            'matched_work_id': 'W1',
            'evidence': evidence(),
        },
        'source': {
            'source_id': 'openalex-frozen-snapshot:test',
            'source_kind': 'openalex-frozen-snapshot-unit',
            'source_path': 'artifacts/change05/main-v5/snapshot/responses/q.json',
            'source_sha256': 'c' * 64,
            'response_unit_checksum': 'd' * 64,
            'response_body_sha256': 'e' * 64,
            'response_query_key': 'q',
            'request_route': 'title-year',
            'request_url': 'https://api.openalex.org/works?filter=title.search:test',
            'retrieved_utc': '2026-10-24T12:00:00+00:00',
            'license': 'CC0 for OpenAlex metadata',
            'work': {
                'work_id': 'W1',
                'title': row['title'],
                'year': row['year'],
                'doi': None,
            },
        },
    }


def response_unit(row, text, request_id='r1'):
    body = {
        'paperId': 'w1',
        'title': row['title'],
        'abstract': text,
        'year': row['year'],
    }
    body_text = json.dumps(body)
    unit = {
        'schema_version': 1,
        'kind': 'metadata-acquisition-response-unit',
        'source': 'semantic-scholar',
        'request_id': request_id,
        'status': 200,
        'body_text': body_text,
        'body_sha256': hashlib.sha256(body_text.encode('utf-8')).hexdigest(),
        'transport_error': None,
        'lookups': [{
            'paper_id': row['id'],
            'kind': 's2-title-year',
            'lookup': 'query-hash',
        }],
        'url': 'https://api.semanticscholar.org/graph/v1/paper/search',
        'retrieved_at': '2026-10-29T20:00:00Z',
    }
    unit['checksum'] = acquire.unit_checksum(unit)
    return unit


class AcceptedRecordIdentityTests(unittest.TestCase):
    def test_stale_paper_metadata_is_rejected(self):
        row = paper()
        text = abstract_text()
        record = accepted_record(row, text)
        record['paper']['title'] = 'A Different Title Entirely'
        _, reason = corpus.validate_accepted_record(
            Path('accepted/1.json'), record, row, 'train', Path('.'), CONFIG)
        self.assertEqual(reason, 'metadata-mismatch:title')

    def test_stale_candidate_year_is_rejected(self):
        row = paper()
        text = abstract_text()
        record = accepted_record(row, text)
        record['identity']['candidate']['year'] = row['year'] - 1
        _, reason = corpus.validate_accepted_record(
            Path('accepted/1.json'), record, row, 'train', Path('.'), CONFIG)
        self.assertEqual(reason, 'identity-candidate-year-mismatch')

    def test_identity_conflict_is_rejected(self):
        row = paper()
        record = accepted_record(row, abstract_text())
        record['identity']['evidence']['contradiction'] = True
        _, reason = corpus.validate_accepted_record(
            Path('accepted/1.json'), record, row, 'train', Path('.'), CONFIG)
        self.assertEqual(reason, 'identity-contradiction')

    def test_accepted_offset_year_evidence_is_allowed(self):
        row = paper()
        evidence_row = {'year_status': 'offset', 'year_delta': 1}
        self.assertIsNone(corpus._candidate_year_reason(
            {'year': row['year'] + 1}, row, evidence_row))
        self.assertEqual(
            corpus._candidate_year_reason(
                {'year': row['year'] + 2}, row, evidence_row),
            'identity-candidate-year-mismatch')
        self.assertEqual(
            corpus._candidate_year_reason(
                {'year': row['year'] + 1}, row,
                {'year_status': 'exact'}),
            'identity-candidate-year-mismatch')


class AbstractContentTests(unittest.TestCase):
    def test_empty_or_tampered_text_is_rejected(self):
        row = paper()
        text = abstract_text()
        self.assertEqual(
            corpus.content_reason(row['title'], '', exact_fingerprint(''), None,
                                  None, CONFIG),
            'abstract-empty')
        self.assertEqual(
            corpus.content_reason(row['title'], text, '0' * 64, None, None,
                                  CONFIG),
            'abstract-checksum-mismatch')
        self.assertEqual(
            corpus.content_reason(row['title'], text, exact_fingerprint(text),
                                  '0' * 64, None, CONFIG),
            'whitespace-checksum-mismatch')
        self.assertEqual(
            corpus.content_reason(row['title'], text, exact_fingerprint(text),
                                  whitespace_fingerprint(text), 1, CONFIG),
            'token-count-mismatch')

    def test_accepted_text_checksum_drift_is_rejected(self):
        row = paper()
        record = accepted_record(row, abstract_text())
        record['abstract']['sha256'] = '0' * 64
        _, reason = corpus.validate_accepted_record(
            Path('accepted/1.json'), record, row, 'train', Path('.'), CONFIG)
        self.assertEqual(reason, 'abstract-checksum-mismatch')

    def test_cached_text_checksum_drift_is_rejected(self):
        row = paper()
        record = cached_record(row, abstract_text())
        record['abstract_sha256'] = '0' * 64
        _, _, reason = corpus.validate_cached_record(
            record, row, 'train', CONFIG)
        self.assertEqual(reason, 'cached-abstract-checksum-mismatch')

    def test_cached_stale_identity_is_rejected(self):
        row = paper()
        record = cached_record(row, abstract_text())
        record['title'] = 'A Different Title Entirely'
        _, _, reason = corpus.validate_cached_record(
            record, row, 'train', CONFIG)
        self.assertEqual(reason, 'metadata-mismatch:title')


class ReusedTextTests(unittest.TestCase):
    def test_same_text_under_different_titles_is_rejected(self):
        text = abstract_text()
        sha = exact_fingerprint(text)
        whitespace = whitespace_fingerprint(text)
        index = corpus.new_text_index()
        corpus.add_text_index(index, 'alpha title', sha, whitespace, '1')
        conflict = corpus.text_index_conflict(
            index, 'beta title', sha, whitespace, '2')
        self.assertEqual(
            conflict['reason'],
            'reused-abstract-text-across-different-titles')
        self.assertEqual(conflict['related_ids'], ['1', '2'])

    def test_same_text_under_same_normalized_title_is_allowed(self):
        text = abstract_text()
        sha = exact_fingerprint(text)
        whitespace = whitespace_fingerprint(text)
        index = corpus.new_text_index()
        corpus.add_text_index(index, 'alpha title', sha, whitespace, '1')
        self.assertIsNone(
            corpus.text_index_conflict(
                index, 'alpha title', sha, whitespace, '2'))


class AcceptedInputGuardTests(unittest.TestCase):
    def test_label_bearing_accepted_record_is_reported_not_loaded(self):
        row = paper()
        record = accepted_record(row, abstract_text())
        record['rating'] = 5
        with tempfile.TemporaryDirectory() as temporary:
            accepted = Path(temporary) / 'accepted'
            accepted.mkdir(parents=True)
            (accepted / '1.json').write_text(
                json.dumps(record), encoding='utf-8')
            records, rejections = corpus.load_accepted_records(temporary)
        self.assertEqual(records, [])
        self.assertEqual(len(rejections), 1)
        self.assertEqual(rejections[0]['reason'], 'label-bearing-input')

    def test_accepted_filename_and_paper_id_must_match(self):
        row = paper()
        record = accepted_record(row, abstract_text())
        with tempfile.TemporaryDirectory() as temporary:
            accepted = Path(temporary) / 'accepted'
            accepted.mkdir(parents=True)
            (accepted / '2.json').write_text(
                json.dumps(record), encoding='utf-8')
            records, rejections = corpus.load_accepted_records(temporary)
        self.assertEqual(records, [])
        self.assertEqual(rejections[0]['reason'],
                         'accepted-paper-id-mismatch')


class ResponseUnitTests(unittest.TestCase):
    def test_response_checksum_drift_is_rejected(self):
        row = paper()
        text = abstract_text()
        record = accepted_record(row, text)
        with tempfile.TemporaryDirectory() as temporary:
            acquisition_dir = Path(temporary)
            responses = acquisition_dir / 'responses'
            responses.mkdir()
            unit = response_unit(row, text)
            (responses / 'r1.json').write_text(
                json.dumps(unit), encoding='utf-8')
            record['source']['response_body_sha256'] = unit['body_sha256']
            _, reason = corpus.validate_accepted_record(
                Path('accepted/1.json'), record, row, 'train',
                acquisition_dir, CONFIG)
        self.assertEqual(reason, 'source-response-checksum-mismatch')

    def test_response_for_another_paper_is_rejected(self):
        row = paper()
        text = abstract_text()
        record = accepted_record(row, text)
        with tempfile.TemporaryDirectory() as temporary:
            acquisition_dir = Path(temporary)
            responses = acquisition_dir / 'responses'
            responses.mkdir()
            unit = response_unit(paper(id='2'), text)
            (responses / 'r1.json').write_text(
                json.dumps(unit), encoding='utf-8')
            record['source']['response_checksum'] = unit['checksum']
            record['source']['response_body_sha256'] = unit['body_sha256']
            _, reason = corpus.validate_accepted_record(
                Path('accepted/1.json'), record, row, 'train',
                acquisition_dir, CONFIG)
        self.assertEqual(reason, 'source-response-not-for-paper')


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_accepted(directory: Path, record: dict, paper_id='1') -> Path:
    accepted = directory / 'accepted'
    accepted.mkdir(parents=True, exist_ok=True)
    path = accepted / f'{paper_id}.json'
    path.write_text(json.dumps(record), encoding='utf-8')
    return path


def _load_unit(directory: Path, relative: str) -> tuple[Path, dict]:
    path = directory / relative
    return path, json.loads(path.read_text(encoding='utf-8'))


def _save_unit(path: Path, unit: dict) -> None:
    unit.pop('checksum', None)
    unit['checksum'] = acquire.unit_checksum(unit)
    path.write_text(json.dumps(unit), encoding='utf-8')


def _body_sha256(unit: dict) -> str:
    return hashlib.sha256(
        json.dumps(unit.get('body'), sort_keys=True).encode('utf-8')
    ).hexdigest()


def _bind_s2(record: dict, path: Path, unit: dict) -> None:
    block = record['identity']['corroboration']['s2']
    block['response_file_sha256'] = _file_sha256(path)
    block['response_checksum'] = unit['checksum']
    block['response_body_sha256'] = unit['body_sha256']


def _bind_openalex(record: dict, path: Path, unit: dict) -> None:
    source = record['source']
    if 'response_file_sha256' in source:
        source['response_file_sha256'] = _file_sha256(path)
    source['response_checksum'] = unit['checksum']
    source['response_body_sha256'] = unit['body_sha256']


class CorroborationTierTests(unittest.TestCase):
    """Consumer regressions for the strict confirmed-source-id tier."""

    @staticmethod
    def _helper():
        import goal_metadata_corroboration
        return goal_metadata_corroboration

    @staticmethod
    def _fixture_factory():
        from tests.test_goal_metadata_corroboration import corroborated_fixture
        return corroborated_fixture

    def _fixture(self, temporary: str) -> dict:
        return self._fixture_factory()(Path(temporary))

    def test_verified_source_authors_can_resolve_original_author_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self._fixture_factory()(
                Path(temporary), authors='Andrew Joseph Reynolds')
            directory = fixture['acquisition_dir']
            record = fixture['record']
            accepted = _write_accepted(directory, record)
            provenance, reason = corpus.validate_accepted_record(
                accepted, record, fixture['paper'], 'train', directory, CONFIG)
        self.assertIsNone(reason)
        self.assertEqual(provenance['identity']['candidate']['authors'],
                         ['Alice Smith', 'Bob Jones'])
        self.assertTrue(
            provenance['identity']['evidence']['original_author_disagreement'])
        self.assertEqual(fixture['paper']['authors'], 'Andrew Joseph Reynolds')

    def test_tampered_s2_response_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self._fixture(temporary)
            directory = fixture['acquisition_dir']
            record = fixture['record']
            path = directory / fixture['s2_file']
            path.write_bytes(path.read_bytes() + b' ')
            accepted = _write_accepted(directory, record)
            _, reason = corpus.validate_accepted_record(
                accepted, record, fixture['paper'], 'train', directory, CONFIG)
        self.assertIsNotNone(reason)
        self.assertTrue(
            reason.startswith('identity-corroboration-rejected:'), reason)

    def test_unbound_s2_lookup_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self._fixture(temporary)
            directory = fixture['acquisition_dir']
            record = fixture['record']
            path, unit = _load_unit(directory, fixture['s2_file'])
            unit['lookups'][0]['paper_id'] = '2'
            _save_unit(path, unit)
            _bind_s2(record, path, unit)
            accepted = _write_accepted(directory, record)
            _, reason = corpus.validate_accepted_record(
                accepted, record, fixture['paper'], 'train', directory, CONFIG)
        self.assertIsNotNone(reason)
        self.assertTrue(
            reason.startswith('identity-corroboration-rejected:'), reason)

    def test_s2_work_paper_id_must_equal_original_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self._fixture(temporary)
            directory = fixture['acquisition_dir']
            record = fixture['record']
            path, unit = _load_unit(directory, fixture['s2_file'])
            unit['body'][0]['paperId'] = 'b' * 40
            unit['body_sha256'] = unit['source_body_sha256'] = _body_sha256(
                unit)
            _save_unit(path, unit)
            _bind_s2(record, path, unit)
            accepted = _write_accepted(directory, record)
            _, reason = corpus.validate_accepted_record(
                accepted, record, fixture['paper'], 'train', directory, CONFIG)
        self.assertIsNotNone(reason)
        self.assertTrue(
            reason.startswith('identity-corroboration-rejected:'), reason)

    def test_tampered_abstract_that_passes_generic_screens_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self._fixture(temporary)
            directory = fixture['acquisition_dir']
            record = fixture['record']
            text = abstract_text('beta', 60)
            record['abstract']['text'] = text
            record['abstract']['sha256'] = exact_fingerprint(text)
            record['abstract']['whitespace_sha256'] = whitespace_fingerprint(
                text)
            record['abstract']['token_count'] = len(text.split())
            accepted = _write_accepted(directory, record)
            _, reason = corpus.validate_accepted_record(
                accepted, record, fixture['paper'], 'train', directory, CONFIG)
        self.assertIsNotNone(reason)
        self.assertTrue(
            reason.startswith('identity-corroboration-rejected:'), reason)

    def test_self_declared_candidate_extra_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self._fixture(temporary)
            directory = fixture['acquisition_dir']
            record = fixture['record']
            record['identity']['candidate']['injected'] = 'self-declared'
            accepted = _write_accepted(directory, record)
            _, reason = corpus.validate_accepted_record(
                accepted, record, fixture['paper'], 'train', directory, CONFIG)
        self.assertIsNotNone(reason)
        self.assertTrue(
            reason.startswith('identity-corroboration-rejected:'), reason)

    def test_source_doi_version_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self._fixture(temporary)
            directory = fixture['acquisition_dir']
            record = fixture['record']
            path, unit = _load_unit(directory, fixture['s2_file'])
            unit['body'][0]['externalIds']['DOI'] = '10.1000/other-version'
            unit['body_sha256'] = unit['source_body_sha256'] = _body_sha256(
                unit)
            _save_unit(path, unit)
            _bind_s2(record, path, unit)
            accepted = _write_accepted(directory, record)
            _, reason = corpus.validate_accepted_record(
                accepted, record, fixture['paper'], 'train', directory, CONFIG)
        self.assertIsNotNone(reason)
        self.assertTrue(
            reason.startswith('identity-corroboration-rejected:'), reason)

    def test_unsupported_corroboration_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self._fixture(temporary)
            directory = fixture['acquisition_dir']
            record = fixture['record']
            record['identity']['corroboration']['schema_version'] = 2
            accepted = _write_accepted(directory, record)
            _, reason = corpus.validate_accepted_record(
                accepted, record, fixture['paper'], 'train', directory, CONFIG)
        self.assertEqual(reason,
                         'identity-corroboration-schema-unsupported')

    def test_missing_corroboration_block_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self._fixture(temporary)
            directory = fixture['acquisition_dir']
            record = fixture['record']
            del record['identity']['corroboration']
            accepted = _write_accepted(directory, record)
            _, reason = corpus.validate_accepted_record(
                accepted, record, fixture['paper'], 'train', directory, CONFIG)
        self.assertEqual(reason, 'identity-corroboration-missing')


    def test_relabelled_generic_record_cannot_forge_corroboration(self):
        helper = self._helper()
        row = paper()
        text = abstract_text()
        record = accepted_record(row, text)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            responses = directory / 'responses'
            responses.mkdir()
            unit = response_unit(row, text)
            (responses / 'r1.json').write_text(
                json.dumps(unit), encoding='utf-8')
            record['source']['response_checksum'] = unit['checksum']
            record['source']['response_body_sha256'] = unit['body_sha256']
            record['identity']['confidence_class'] = helper.CONFIDENCE
            record['identity']['corroboration'] = {
                'schema_version': 1,
                's2': {
                    'response_file': 'responses/missing.json',
                    'response_file_sha256': '0' * 64,
                    'response_checksum': '0' * 64,
                    'response_body_sha256': '0' * 64,
                    'work_id': 'a' * 40,
                },
            }
            accepted = _write_accepted(directory, record)
            _, reason = corpus.validate_accepted_record(
                accepted, record, row, 'train', directory, CONFIG)
        self.assertIsNotNone(reason)
        self.assertTrue(
            reason.startswith('identity-corroboration-rejected:'), reason)

    def test_generic_record_keeps_existing_acceptance_behavior(self):
        row = paper()
        text = abstract_text()
        record = accepted_record(row, text)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            responses = directory / 'responses'
            responses.mkdir()
            unit = response_unit(row, text)
            (responses / 'r1.json').write_text(
                json.dumps(unit), encoding='utf-8')
            record['source']['response_checksum'] = unit['checksum']
            record['source']['response_body_sha256'] = unit['body_sha256']
            record['source']['lookup_kind'] = 's2-title-year'
            record['source']['lookup_value'] = 'query-hash'
            accepted = _write_accepted(directory, record)
            provenance, reason = corpus.validate_accepted_record(
                accepted, record, row, 'train', directory, CONFIG)
        self.assertIsNone(reason)
        self.assertEqual(provenance['identity']['confidence_class'],
                         'confirmed-title-year-context')
        self.assertNotIn('corroboration', provenance)
        self.assertNotIn('corroboration', provenance['identity'])

    def test_unsupported_confidence_class_is_still_rejected(self):
        row = paper()
        record = accepted_record(row, abstract_text())
        record['identity']['confidence_class'] = 'confirmed-forged-tier'
        _, reason = corpus.validate_accepted_record(
            Path('accepted/1.json'), record, row, 'train', Path('.'), CONFIG)
        self.assertEqual(reason, 'identity-confidence-class-unsupported')



if __name__ == '__main__':
    unittest.main()
