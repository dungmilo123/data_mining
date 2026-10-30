"""Consumer-visible regressions for strict two-source corroboration.

The tests build real acquisition-shaped response units on disk, construct
accepted records through the builder path, replay them through
``verify_record`` and exercise the offline CLI.  No network, labels, GPU or
real artifact mutation is involved.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

import goal_metadata_acquire as acquisition  # noqa: E402
import goal_metadata_corroboration as corroboration  # noqa: E402
from reading_priority.abstract_enrichment.config import load_config  # noqa: E402
from reading_priority.abstract_enrichment.matching import plan_routes  # noqa: E402

CONFIG, CONFIG_SHA256 = load_config(ROOT / 'experiments/abstracts.json')

LONG_ABSTRACT = (
    'This paper studies logic programming semantics and presents a new '
    'operational account with proofs, examples, and an evaluation of the '
    'resulting reasoning procedure for knowledge representation tasks.')
OTHER_ABSTRACT = (
    'A different study about answer set programming investigates grounding '
    'bottlenecks, lazy rule evaluation and compilation techniques with '
    'several worked examples and an experimental comparison of solvers.')
_MISSING = object()


def inverted_index(text):
    index = {}
    for position, word in enumerate(text.split()):
        index.setdefault(word, []).append(position)
    return index


def _sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path):
    return _sha256_bytes(Path(path).read_bytes())


def _body_sha(body):
    return _sha256_bytes(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode('utf-8'))


def _request_id(seed):
    return _sha256_bytes(seed.encode('utf-8'))


def openalex_work(work_id, title, year, abstract, *, authors, doi=None,
                  venue='ICLP'):
    work = {
        'id': f'https://openalex.org/{work_id}',
        'display_name': title,
        'publication_year': year,
        'authorships': [
            {'author': {'display_name': name}} for name in authors],
        'primary_location': {'source': {'display_name': venue}},
        'type': 'article',
    }
    if doi is not None:
        work['doi'] = doi if doi.startswith('http') else f'https://doi.org/{doi}'
    if abstract is not None:
        work['abstract_inverted_index'] = inverted_index(abstract)
    return work


def _s2_work(s2_hash, title, year, authors, doi, abstract, *, venue='ICLP',
             returned_id=None):
    external = {'CorpusId': 4242}
    if doi is not None:
        external['DOI'] = doi
    return {
        'paperId': returned_id or s2_hash,
        'title': title,
        'abstract': abstract,
        'year': year,
        'venue': venue,
        'authors': [{'name': name} for name in authors],
        'externalIds': external,
        'publicationVenue': {'name': venue},
        'url': f'https://www.semanticscholar.org/paper/{s2_hash}',
    }


def _finalize_unit(unit):
    body = unit.get('body')
    sha = _body_sha(body)
    unit['body_sha256'] = sha
    unit['source_body_sha256'] = sha
    unit['body_text'] = None
    unit['body_base64'] = None
    unit['parse_error'] = None
    unit['transport_error'] = None
    unit['redacted'] = False
    unit.pop('checksum', None)
    unit['checksum'] = acquisition.unit_checksum(unit)
    return unit


def _write_unit(directory, unit):
    path = Path(directory) / 'responses' / f'{unit["request_id"]}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(unit, indent=2, sort_keys=True, ensure_ascii=False) + '\n',
        encoding='utf-8')
    return f'responses/{path.name}'


def _s2_unit(directory, *, paper_id, s2_hash, work, lookup_kind,
             lookup_value):
    identifier = (lookup_value if lookup_kind == 's2-paperhash'
                  else f'DOI:{lookup_value}')
    unit = {
        'schema_version': acquisition.UNIT_SCHEMA,
        'kind': 'metadata-acquisition-response-unit',
        'request_id': _request_id(
            f's2:{paper_id}:{identifier}:{json.dumps(work, sort_keys=True)}'),
        'source': 'semantic-scholar',
        'source_kind': 's2-batch',
        'method': 'POST',
        'url': (f'{acquisition.S2_BASE}/paper/batch?fields='
                + ','.join(acquisition.S2_FIELDS)),
        'request_body': {'ids': [identifier]},
        'request_fields': list(acquisition.S2_FIELDS),
        'lookups': [{
            'paper_id': paper_id,
            'kind': lookup_kind,
            'lookup': lookup_value,
        }],
        'query_meta': {'batch_kinds': {lookup_kind: 1},
                       'ids': [identifier]},
        'access_mode': 'anonymous',
        'status': 200,
        'response_headers': {'content-type': 'application/json'},
        'body': [work],
        'retrieved_at': '2026-10-30T00:00:00Z',
        'elapsed_seconds': 0.01,
        'stop_reason': None,
    }
    return _write_unit(directory, _finalize_unit(unit))


def _oauth_unit(directory, *, paper, work, works, kind, canonical_doi):
    paper_id = paper['id']
    if kind == 'openalex-doi':
        select = ','.join(CONFIG['source']['select_fields'])
        lookup_value = canonical_doi
        unit_url = (f'{acquisition.OPENALEX_BASE}/works/doi:'
                    f'{quote(canonical_doi, safe="/")}?select={select}')
        body = work
        query_meta = {'doi': canonical_doi}
    elif kind == 'openalex-work-id':
        select = ','.join(CONFIG['source']['select_fields'])
        lookup_value = work['id'].rsplit('/', 1)[-1]
        unit_url = (f'{acquisition.OPENALEX_BASE}/works?filter=ids.openalex:'
                    f'{lookup_value}&per-page=1&select={select}')
        body = {
            'meta': {'count': len(works), 'per_page': len(works)},
            'results': works,
        }
        query_meta = {
            'work_ids': [lookup_value],
            'per_page': len(works),
            'references': None,
        }
    elif kind == 'openalex-title-year':
        six = {key: paper[key] for key in
               ('id', 'title', 'venue', 'year', 'authors', 'doi')}
        query = plan_routes(six, CONFIG)[1]['query']
        lookup_value = query['query_key']
        unit_url = query['url']
        body = {
            'meta': {'count': len(works), 'per_page': len(works)},
            'results': works,
        }
        query_meta = {
            'route': 'title-year',
            'year': six['year'],
            'title_sha256': acquisition.sha256_text(
                ' '.join(six['title'].split())),
        }
    else:
        raise ValueError(f'unsupported fixture OpenAlex kind {kind!r}')
    unit = {
        'schema_version': acquisition.UNIT_SCHEMA,
        'kind': 'metadata-acquisition-response-unit',
        'request_id': _request_id(
            f'oa:{paper_id}:{kind}:{json.dumps(body, sort_keys=True)}'),
        'source': 'openalex',
        'source_kind': kind,
        'method': 'GET',
        'url': unit_url,
        'request_body': None,
        'request_fields': list(CONFIG['source']['select_fields']),
        'lookups': [{
            'paper_id': paper_id,
            'kind': kind,
            'lookup': lookup_value,
        }],
        'query_meta': query_meta,
        'access_mode': 'anonymous',
        'status': 200,
        'response_headers': {'content-type': 'application/json'},
        'body': body,
        'retrieved_at': '2026-10-30T00:00:00Z',
        'elapsed_seconds': 0.01,
        'stop_reason': None,
    }
    return _write_unit(directory, _finalize_unit(unit))


def corroborated_fixture(
        directory, *, paper_id='1',
        title='A Study of Logic Programming Semantics', venue='iclp',
        year=2021, authors='Alice Smith, Bob Jones', dataset='train',
        canonical_doi='10.1000/xyz', s2_hash=None, paper_doi=None,
        oa_work_id='W123', s2_authors=('Alice Smith', 'Bob Jones'),
        oa_authors=('Alice Smith', 'Bob Jones'), s2_title=None,
        oa_title=None, s2_year=None, oa_year=None, s2_doi=_MISSING,
        oa_doi=_MISSING, abstract=LONG_ABSTRACT, oa_venue='ICLP',
        s2_venue='ICLP', oa_kind='openalex-doi', extra_oa_works=(),
        s2_lookup_kind='s2-paperhash', s2_returned_id=None,
        allow_rejection=False):
    """Write two verified raw units and return the builder-produced record.

    ``directory`` is the acquisition directory to populate.  The returned
    mapping contains ``paper``, ``record`` (or ``None`` plus ``error`` when
    ``allow_rejection`` is true), ``acquisition_dir``, ``s2_file``,
    ``oa_file``, their precomputed ``s2_file_sha256``/``oa_file_sha256`` and
    ``config``.  Precomputed hashes remain usable after a temporary directory
    context exits.
    """
    directory = Path(directory)
    s2_hash = s2_hash or hashlib.sha1(canonical_doi.encode('utf-8')).hexdigest()
    paper_doi = (paper_doi if paper_doi is not None
                 else f'https://www.semanticscholar.org/paper/{s2_hash}')
    paper = {
        'id': paper_id,
        'title': title,
        'venue': venue,
        'year': year,
        'authors': authors,
        'doi': paper_doi,
        'dataset': dataset,
    }
    s2_doi_value = canonical_doi if s2_doi is _MISSING else s2_doi
    oa_doi_value = canonical_doi if oa_doi is _MISSING else oa_doi
    s2_work = _s2_work(
        s2_hash, s2_title or title, year if s2_year is None else s2_year,
        s2_authors, s2_doi_value, abstract, venue=s2_venue,
        returned_id=s2_returned_id)
    s2_value = (s2_hash if s2_lookup_kind == 's2-paperhash'
                else canonical_doi)
    s2_file = _s2_unit(
        directory, paper_id=paper_id, s2_hash=s2_hash, work=s2_work,
        lookup_kind=s2_lookup_kind, lookup_value=s2_value)

    openalex = openalex_work(
        oa_work_id, oa_title or title, year if oa_year is None else oa_year,
        abstract, authors=oa_authors, doi=oa_doi_value, venue=oa_venue)
    works = [openalex, *extra_oa_works]
    if oa_kind in ('openalex-doi', 'openalex-work-id') and len(works) != 1:
        raise ValueError(f'an {oa_kind} fixture returns exactly one work')
    oa_file = _oauth_unit(
        directory, paper=paper, work=openalex, works=works, kind=oa_kind,
        canonical_doi=canonical_doi)

    scan = corroboration._scan_acquisitions([directory])
    record = None
    error = None
    try:
        record = corroboration._build_record(paper, scan['units'], CONFIG)
    except corroboration.CorroborationError as exc:
        error = str(exc)
        if not allow_rejection:
            raise
    return {
        'paper': paper,
        'record': record,
        'error': error,
        'acquisition_dir': directory,
        's2_file': s2_file,
        'oa_file': oa_file,
        's2_file_sha256': _sha256_file(directory / s2_file),
        'oa_file_sha256': _sha256_file(directory / oa_file),
        'config': CONFIG,
    }


def _mutate_unit(directory, relative, mutate):
    path = Path(directory) / relative
    unit = json.loads(path.read_text(encoding='utf-8'))
    mutate(unit)
    body = unit.get('body')
    unit['body_sha256'] = _body_sha(body)
    unit['source_body_sha256'] = unit['body_sha256']
    unit.pop('checksum', None)
    unit['checksum'] = acquisition.unit_checksum(unit)
    path.write_text(
        json.dumps(unit, indent=2, sort_keys=True, ensure_ascii=False) + '\n',
        encoding='utf-8')
    return unit


def _refresh_record_unit(record, directory, relative):
    unit = json.loads((Path(directory) / relative).read_text(encoding='utf-8'))
    file_sha = _sha256_file(Path(directory) / relative)
    if relative == record['source']['response_file']:
        block = record['source']
    elif relative == record['identity']['corroboration']['s2'][
            'response_file']:
        block = record['identity']['corroboration']['s2']
    else:
        raise AssertionError(f'unrelated response {relative}')
    block['response_checksum'] = unit['checksum']
    block['response_body_sha256'] = unit['body_sha256']
    block['response_file_sha256'] = file_sha


def _write_dataset(path, papers, *, training):
    header = ['id', 'title', 'venue', 'year', 'authors', 'doi']
    if training:
        header.append('Label')
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for paper in papers:
            row = [paper[key] for key in
                   ('id', 'title', 'venue', 'year', 'authors', 'doi')]
            if training:
                row.append('5')
            writer.writerow(row)


def _write_base_corpus(path, papers, abstracts, work_ids=None):
    work_ids = work_ids or {}
    rows = []
    for paper in papers:
        abstract = abstracts.get(paper['id'])
        row = {key: paper[key] for key in
               ('id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset')}
        row['abstract'] = abstract
        row['abstract_sha256'] = (
            _sha256_bytes(abstract.encode('utf-8')) if abstract else None)
        provenance = None
        if abstract and paper['id'] in work_ids:
            work_id = work_ids[paper['id']]
            provenance = {'identity': {
                'candidate': {'work_id': work_id},
                'matched_work_id': work_id,
            }}
        row['abstract_provenance'] = provenance
        rows.append(row)
    document = {
        'schema_version': 1,
        'kind': 'reading-priority-metadata-corpus',
        'papers': rows,
    }
    Path(path).write_text(json.dumps(document, indent=2), encoding='utf-8')


def _cli_papers():
    first = {
        'id': '1',
        'title': 'A Study of Logic Programming Semantics',
        'venue': 'iclp',
        'year': 2021,
        'authors': 'Alice Smith, Bob Jones',
        'doi': '',
        'dataset': 'train',
    }
    second = {
        'id': '2',
        'title': 'A Different Covered Paper About Solver Engineering',
        'venue': 'cav',
        'year': 2020,
        'authors': 'Carol Jones',
        'doi': '',
        'dataset': 'test',
    }
    return first, second


def _run_cli(tmp, *, base, acquisition, first, second, out_name='out'):
    train = Path(tmp) / 'train.csv'
    test = Path(tmp) / 'test_formatted.csv'
    _write_dataset(train, [first], training=True)
    _write_dataset(test, [second], training=False)
    out = Path(tmp) / out_name
    status = corroboration.main([
        '--base-corpus', str(base),
        '--acquisition', str(acquisition),
        '--out', str(out),
        '--train', str(train),
        '--test', str(test),
        '--config', str(ROOT / 'experiments/abstracts.json'),
    ])
    return status, out


class CorroborationReplayTests(unittest.TestCase):
    def test_positive_record_replays_and_records_author_disagreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = corroborated_fixture(
                Path(tmp) / 'acq', authors='Andrew Joseph Reynolds')
            record = fixture['record']
            paper = fixture['paper']
            self.assertEqual(record['identity']['confidence_class'],
                             corroboration.CONFIDENCE)
            evidence = record['identity']['evidence']
            self.assertEqual(evidence['original_author_status'],
                             'contradiction')
            self.assertTrue(evidence['original_author_disagreement'])
            self.assertEqual(evidence['matcher_confidence_class'],
                             'confirmed-doi-title-year')
            self.assertEqual(evidence['author_status'], 'match')
            self.assertEqual(record['abstract']['text'], LONG_ABSTRACT)
            self.assertEqual(
                record['identity']['corroboration']['s2']['work_id'],
                hashlib.sha1(b'10.1000/xyz').hexdigest())
            self.assertEqual(
                record['source']['lookup_kind'], 'openalex-doi')
            result = corroboration.verify_record(
                record, paper, fixture['acquisition_dir'], CONFIG)
            self.assertEqual(sorted(result), ['candidate', 'evidence', 'raw'])
            self.assertEqual(result['candidate'],
                             record['identity']['candidate'])
            self.assertEqual(result['evidence'], evidence)
            self.assertEqual(
                result['raw']['openalex']['response_file_sha256'],
                _sha256_file(Path(tmp) / 'acq' / fixture['oa_file']))
            self.assertEqual(
                result['raw']['s2']['response_file_sha256'],
                _sha256_file(Path(tmp) / 'acq' / fixture['s2_file']))
            self.assertEqual(result['raw']['openalex']['work_id'], 'W123')
            self.assertEqual(
                result['raw']['s2']['work_id'],
                record['identity']['corroboration']['s2']['work_id'])

    def test_declared_fields_are_not_trusted(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = corroborated_fixture(Path(tmp) / 'acq')
            base = fixture['record']

            def set_paper(record):
                record['paper']['title'] = 'Tampered Paper Title'

            def set_confidence(record):
                record['identity']['confidence_class'] = (
                    'confirmed-doi-title-year')

            def set_candidate(record):
                record['identity']['candidate']['doi'] = '10.1000/other'

            def set_evidence(record):
                record['identity']['evidence']['venue_status'] = (
                    'contradiction')

            def set_text(record):
                record['abstract']['text'] = OTHER_ABSTRACT

            def set_source_checksum(record):
                record['source']['response_checksum'] = '0' * 64

            def set_file_sha(record):
                record['identity']['corroboration']['s2'][
                    'response_file_sha256'] = '0' * 64

            def add_corroboration_key(record):
                record['identity']['corroboration']['extra'] = True

            mutations = {
                'paper': set_paper,
                'confidence': set_confidence,
                'candidate': set_candidate,
                'evidence': set_evidence,
                'abstract': set_text,
                'source-checksum': set_source_checksum,
                's2-file-sha': set_file_sha,
                'corroboration-shape': add_corroboration_key,
            }
            for name, mutate in mutations.items():
                with self.subTest(name=name):
                    record = copy.deepcopy(base)
                    mutate(record)
                    with self.assertRaises(corroboration.CorroborationError):
                        corroboration.verify_record(
                            record, fixture['paper'],
                            fixture['acquisition_dir'], CONFIG)

    def test_tampered_raw_abstract_is_recomputed_not_echoed(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = corroborated_fixture(Path(tmp) / 'acq')
            record = copy.deepcopy(fixture['record'])

            def mutate(unit):
                unit['body']['abstract_inverted_index'] = inverted_index(
                    OTHER_ABSTRACT)

            _mutate_unit(fixture['acquisition_dir'], fixture['oa_file'], mutate)
            _refresh_record_unit(
                record, fixture['acquisition_dir'], fixture['oa_file'])
            with self.assertRaises(corroboration.CorroborationError) as caught:
                corroboration.verify_record(
                    record, fixture['paper'], fixture['acquisition_dir'],
                    CONFIG)
            self.assertIn('abstract-mismatch', str(caught.exception))

    def test_tampered_raw_doi_is_rejected_as_version_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = corroborated_fixture(Path(tmp) / 'acq')
            record = copy.deepcopy(fixture['record'])

            def mutate(unit):
                unit['body']['doi'] = 'https://doi.org/10.1000/other'

            _mutate_unit(fixture['acquisition_dir'], fixture['oa_file'], mutate)
            _refresh_record_unit(
                record, fixture['acquisition_dir'], fixture['oa_file'])
            with self.assertRaises(corroboration.CorroborationError) as caught:
                corroboration.verify_record(
                    record, fixture['paper'], fixture['acquisition_dir'],
                    CONFIG)
            self.assertIn('source-title-doi-version-conflict',
                          str(caught.exception))

    def test_tampered_s2_doi_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = corroborated_fixture(Path(tmp) / 'acq')
            record = copy.deepcopy(fixture['record'])

            def mutate(unit):
                unit['body'][0]['externalIds']['DOI'] = '10.1000/other'

            _mutate_unit(fixture['acquisition_dir'], fixture['s2_file'], mutate)
            _refresh_record_unit(
                record, fixture['acquisition_dir'], fixture['s2_file'])
            with self.assertRaises(corroboration.CorroborationError) as caught:
                corroboration.verify_record(
                    record, fixture['paper'], fixture['acquisition_dir'],
                    CONFIG)
            self.assertIn('source-title-doi-version-conflict',
                          str(caught.exception))

    def test_work_id_lookup_builds_and_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = corroborated_fixture(
                Path(tmp) / 'acq', oa_kind='openalex-work-id')
            record = fixture['record']
            self.assertEqual(record['source']['lookup_kind'],
                             'openalex-work-id')
            self.assertEqual(record['source']['lookup_value'], 'W123')
            result = corroboration.verify_record(
                record, fixture['paper'], fixture['acquisition_dir'], CONFIG)
            self.assertEqual(result['candidate']['work_id'], 'W123')

    def test_unsafe_response_paths_and_schemas_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = corroborated_fixture(Path(tmp) / 'acq')
            record = copy.deepcopy(fixture['record'])
            record['identity']['corroboration']['s2']['response_file'] = (
                '../s2.json')
            with self.assertRaises(corroboration.CorroborationError):
                corroboration.verify_record(
                    record, fixture['paper'], fixture['acquisition_dir'],
                    CONFIG)
            record = copy.deepcopy(fixture['record'])
            record['source']['response_file'] = 'responses/../oa.json'
            with self.assertRaises(corroboration.CorroborationError):
                corroboration.verify_record(
                    record, fixture['paper'], fixture['acquisition_dir'],
                    CONFIG)
            record = copy.deepcopy(fixture['record'])
            record['schema_version'] = 2
            with self.assertRaises(corroboration.CorroborationError):
                corroboration.verify_record(
                    record, fixture['paper'], fixture['acquisition_dir'],
                    CONFIG)


class StrictProofTests(unittest.TestCase):
    def test_s2_lookup_must_be_exact_paperhash(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = corroborated_fixture(
                Path(tmp) / 'acq', s2_lookup_kind='s2-doi',
                allow_rejection=True)
            self.assertIsNone(fixture['record'])
            self.assertIn('no-s2-support', fixture['error'])

    def test_s2_returned_paper_id_must_match_exact_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = corroborated_fixture(
                Path(tmp) / 'acq', s2_returned_id='b' * 40,
                allow_rejection=True)
            self.assertIn('s2-returned-paper-id-mismatch',
                          fixture['error'])

    def test_s2_canonical_title_year_doi_authors_are_required(self):
        cases = {
            'year': ({'s2_year': 2022}, 's2-canonical-year-mismatch'),
            'title': ({'s2_title': 'A Completely Different Title'},
                      's2-canonical-title-mismatch'),
            'doi': ({'s2_doi': None}, 's2-canonical-doi-missing'),
            'authors': ({'s2_authors': ()},
                        's2-canonical-authors-missing'),
        }
        for name, (options, expected) in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                with self.subTest(name=name):
                    fixture = corroborated_fixture(
                        Path(tmp) / 'acq', allow_rejection=True, **options)
                    self.assertIsNone(fixture['record'])
                    self.assertIn(expected, fixture['error'])

    def test_openalex_version_year_and_author_conflicts(self):
        cases = {
            'doi-version': ({'oa_doi': '10.1000/other'},
                            'source-title-doi-version-conflict'),
            'year-version': ({'oa_year': 2022},
                             'source-title-year-version-conflict'),
            'author-conflict': (
                {'oa_authors': ('Carol Danvers', 'Bruce Wayne')},
                'venue-or-author-contradiction'),
        }
        for name, (options, expected) in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                with self.subTest(name=name):
                    fixture = corroborated_fixture(
                        Path(tmp) / 'acq', allow_rejection=True, **options)
                    self.assertIsNone(fixture['record'])
                    self.assertIn(expected, fixture['error'])

    def test_ambiguous_title_versions_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            extra = openalex_work(
                'W999', 'A Study of Logic Programming Semantics', 2021,
                LONG_ABSTRACT, authors=('Alice Smith', 'Bob Jones'),
                doi='10.1000/xyz')
            fixture = corroborated_fixture(
                Path(tmp) / 'acq', oa_kind='openalex-title-year',
                extra_oa_works=[extra], allow_rejection=True)
            self.assertIsNone(fixture['record'])
            self.assertIn('ambiguous-openalex-identity', fixture['error'])

    def test_title_search_version_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            extra = openalex_work(
                'W999', 'A Study of Logic Programming Semantics', 2021,
                LONG_ABSTRACT, authors=('Alice Smith', 'Bob Jones'),
                doi='10.1000/other')
            fixture = corroborated_fixture(
                Path(tmp) / 'acq', oa_kind='openalex-title-year',
                extra_oa_works=[extra], allow_rejection=True)
            self.assertIsNone(fixture['record'])
            self.assertIn('source-title-doi-version-conflict',
                          fixture['error'])

    def test_unusable_abstract_content_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = corroborated_fixture(
                Path(tmp) / 'acq', abstract='Too short.',
                allow_rejection=True)
            self.assertIn('abstract-screen:too_short', fixture['error'])
        with tempfile.TemporaryDirectory() as tmp:
            fixture = corroborated_fixture(
                Path(tmp) / 'acq', abstract=None, allow_rejection=True)
            self.assertIn('source-abstract-missing', fixture['error'])


class BuilderCliTests(unittest.TestCase):
    def _positive(self, tmp):
        tmp = Path(tmp)
        first, second = _cli_papers()
        fixture = corroborated_fixture(
            tmp / 'acq', paper_id=first['id'], title=first['title'],
            venue=first['venue'], year=first['year'],
            authors=first['authors'], dataset=first['dataset'])
        first['doi'] = fixture['paper']['doi']
        second['doi'] = ('https://www.semanticscholar.org/paper/'
                         + 'c' * 40)
        base = tmp / 'base.json'
        _write_base_corpus(
            base, [first, second],
            {first['id']: None, second['id']: OTHER_ABSTRACT},
            {second['id']: 'Wbase'})
        return first, second, fixture, base

    def test_builder_writes_replayable_accepted_record_and_skips_covered(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            first, second, fixture, base = self._positive(tmp)
            status, out = _run_cli(
                tmp, base=base, acquisition=tmp / 'acq', first=first,
                second=second)
            self.assertEqual(status, 0)
            accepted = out / 'accepted' / '1.json'
            self.assertTrue(accepted.is_file())
            self.assertFalse((out / 'accepted' / '2.json').exists())
            record = json.loads(accepted.read_text(encoding='utf-8'))
            self.assertEqual(record['identity']['confidence_class'],
                             corroboration.CONFIDENCE)
            summary = json.loads(
                (out / 'summary.json').read_text(encoding='utf-8'))
            self.assertFalse(summary['labels_used'])
            self.assertEqual(summary['counts']['accepted'], 1)
            self.assertEqual(summary['counts']['already_covered'], 1)
            self.assertEqual(summary['accepted_by_dataset'], {'train': 1})
            self.assertEqual(summary['counts']['copied_response_units'], 2)
            self.assertEqual(summary['config']['sha256'], CONFIG_SHA256)
            self.assertTrue(summary['command']['argv'])
            self.assertEqual(
                summary['inputs']['base_corpus']['sha256'],
                _sha256_file(base))
            self.assertEqual(
                summary['source_code']['builder']['sha256'],
                _sha256_file(ROOT / 'scripts' /
                             'goal_metadata_corroboration.py'))
            self.assertEqual(
                summary['inputs']['response_files'],
                {key: _sha256_file(Path(tmp) / 'acq' / key)
                 for key in summary['inputs']['response_files']})
            for relative in summary['copied_response_files']:
                self.assertEqual(
                    (out / relative).read_bytes(),
                    (Path(tmp) / 'acq' / relative).read_bytes())
            result = corroboration.verify_record(
                record, first, out, CONFIG)
            self.assertEqual(result['candidate']['work_id'], 'W123')

    def test_builder_refuses_to_overwrite_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            first, second, fixture, base = self._positive(tmp)
            status, out = _run_cli(
                tmp, base=base, acquisition=tmp / 'acq', first=first,
                second=second)
            self.assertEqual(status, 0)
            before = (out / 'accepted' / '1.json').read_bytes()
            status, _ = _run_cli(
                tmp, base=base, acquisition=tmp / 'acq', first=first,
                second=second)
            self.assertEqual(status, 2)
            self.assertEqual((out / 'accepted' / '1.json').read_bytes(),
                             before)

    def test_cross_title_abstract_reuse_against_base_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            first, second = _cli_papers()
            fixture = corroborated_fixture(
                tmp / 'acq', paper_id=first['id'], title=first['title'],
                venue=first['venue'], year=first['year'],
                authors=first['authors'], dataset=first['dataset'],
                abstract=LONG_ABSTRACT)
            first['doi'] = fixture['paper']['doi']
            second['doi'] = ('https://www.semanticscholar.org/paper/'
                             + 'c' * 40)
            base = tmp / 'base.json'
            _write_base_corpus(
                base, [first, second],
                {first['id']: None, second['id']: LONG_ABSTRACT},
                {second['id']: 'Wbase'})
            status, out = _run_cli(
                tmp, base=base, acquisition=tmp / 'acq', first=first,
                second=second)
            self.assertEqual(status, 0)
            self.assertFalse((out / 'accepted' / '1.json').exists())
            summary = json.loads(
                (out / 'summary.json').read_text(encoding='utf-8'))
            reasons = summary['rejection_counts']
            self.assertEqual(reasons.get('cross-title-abstract-reuse'), 1)

    def test_cross_title_work_reuse_against_base_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            first, second = _cli_papers()
            fixture = corroborated_fixture(
                tmp / 'acq', paper_id=first['id'], title=first['title'],
                venue=first['venue'], year=first['year'],
                authors=first['authors'], dataset=first['dataset'])
            first['doi'] = fixture['paper']['doi']
            second['doi'] = ('https://www.semanticscholar.org/paper/'
                             + 'c' * 40)
            base = tmp / 'base.json'
            _write_base_corpus(
                base, [first, second],
                {first['id']: None, second['id']: OTHER_ABSTRACT},
                {second['id']: 'W123'})
            status, out = _run_cli(
                tmp, base=base, acquisition=tmp / 'acq', first=first,
                second=second)
            self.assertEqual(status, 0)
            summary = json.loads(
                (out / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(
                summary['rejection_counts'].get('cross-title-work-reuse'), 1)

    def test_cross_title_whitespace_reuse_against_base_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            first, second = _cli_papers()
            fixture = corroborated_fixture(
                tmp / 'acq', paper_id=first['id'], title=first['title'],
                venue=first['venue'], year=first['year'],
                authors=first['authors'], dataset=first['dataset'],
                abstract=LONG_ABSTRACT)
            first['doi'] = fixture['paper']['doi']
            second['doi'] = ('https://www.semanticscholar.org/paper/'
                             + 'c' * 40)
            shifted = LONG_ABSTRACT.replace(' ', '\n', 1)
            self.assertNotEqual(_sha256_bytes(shifted.encode('utf-8')),
                                _sha256_bytes(LONG_ABSTRACT.encode('utf-8')))
            base = tmp / 'base.json'
            _write_base_corpus(
                base, [first, second],
                {first['id']: None, second['id']: shifted},
                {second['id']: 'Wbase'})
            status, out = _run_cli(
                tmp, base=base, acquisition=tmp / 'acq', first=first,
                second=second)
            self.assertEqual(status, 0)
            summary = json.loads(
                (out / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(
                summary['rejection_counts'].get(
                    'cross-title-whitespace-reuse'), 1)

    def test_stale_base_metadata_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            first, second = _cli_papers()
            fixture = corroborated_fixture(
                tmp / 'acq', paper_id=first['id'], title=first['title'],
                venue=first['venue'], year=first['year'],
                authors=first['authors'], dataset=first['dataset'])
            first['doi'] = fixture['paper']['doi']
            second['doi'] = ('https://www.semanticscholar.org/paper/'
                             + 'c' * 40)
            stale = dict(second)
            stale['title'] = 'A Stale Corpus Title That No Longer Matches'
            base = tmp / 'base.json'
            _write_base_corpus(
                base, [first, stale],
                {first['id']: None, stale['id']: OTHER_ABSTRACT})
            status, out = _run_cli(
                tmp, base=base, acquisition=tmp / 'acq', first=first,
                second=second)
            self.assertEqual(status, 2)
            self.assertFalse(out.exists())

    def test_builder_reports_version_conflict_without_accepting(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            first, second = _cli_papers()
            fixture = corroborated_fixture(
                tmp / 'acq', paper_id=first['id'], title=first['title'],
                venue=first['venue'], year=first['year'],
                authors=first['authors'], dataset=first['dataset'],
                oa_doi='10.1000/other', allow_rejection=True)
            first['doi'] = fixture['paper']['doi']
            second['doi'] = ('https://www.semanticscholar.org/paper/'
                             + 'c' * 40)
            base = tmp / 'base.json'
            _write_base_corpus(
                base, [first, second],
                {first['id']: None, second['id']: OTHER_ABSTRACT})
            status, out = _run_cli(
                tmp, base=base, acquisition=tmp / 'acq', first=first,
                second=second)
            self.assertEqual(status, 0)
            summary = json.loads(
                (out / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['counts']['accepted'], 0)
            self.assertEqual(
                summary['rejection_counts'].get(
                    'source-title-doi-version-conflict'), 1)

    def test_missing_original_s2_hash_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            first, second = _cli_papers()
            fixture = corroborated_fixture(
                tmp / 'acq', paper_id=first['id'], title=first['title'],
                venue=first['venue'], year=first['year'],
                authors=first['authors'], dataset=first['dataset'])
            first['doi'] = '10.1000/real-doi-without-s2-hash'
            second['doi'] = ('https://www.semanticscholar.org/paper/'
                             + 'c' * 40)
            base = tmp / 'base.json'
            _write_base_corpus(
                base, [first, second],
                {first['id']: None, second['id']: OTHER_ABSTRACT})
            status, out = _run_cli(
                tmp, base=base, acquisition=tmp / 'acq', first=first,
                second=second)
            self.assertEqual(status, 0)
            summary = json.loads(
                (out / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(
                summary['rejection_counts'].get(
                    'no-original-s2-paperhash'), 1)


if __name__ == '__main__':
    unittest.main()
