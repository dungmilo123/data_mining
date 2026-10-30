"""Label-blind abstract/metadata coverage audit and on-disk cache recovery.

This driver never reads researcher ratings and never touches the network.  It
reports the exact baseline coverage of the frozen Change 05 snapshot, emits the
pending queue used by supplemental acquisition, and recovers abstracts only from
already-downloaded public response units whose records pass the *existing*
accepted identity and content rules.  Baseline text is never overwritten.

Recovery acceptance deliberately reuses
``abstract_enrichment.matching.evaluate_candidates`` and
``abstract_enrichment.abstracts.reconstruct``/``screen_content``.  There is no
fuzzy-title, DOI-only or provider-ranking fallback: exact normalized title is a
candidate filter, and the accepted rule still decides identity.  Placeholder,
title-copy, too-short, malformed and ambiguous records stay rejected.

No labels are materialized.  ``labels_used`` is false throughout, including the
audit and the separate recovery corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from reading_priority import data
from reading_priority.abstract_enrichment.abstracts import (
    exact_fingerprint, reconstruct, screen_content, token_count,
    whitespace_fingerprint)
from reading_priority.abstract_enrichment.cache import (
    load_snapshot, unit_checksum)
from reading_priority.abstract_enrichment.config import (
    EnrichmentError, load_config)
from reading_priority.abstract_enrichment.io import write_json
from reading_priority.abstract_enrichment.matching import (
    candidate_from_work, evaluate_candidates, normalize_doi, normalize_title,
    split_authors)
from reading_priority.abstract_enrichment.metadata import paper_fingerprint
from reading_priority.splits import fingerprint

DEFAULT_SNAPSHOT = ROOT / 'artifacts/change05/main-v5/snapshot'
DEFAULT_TRAIN = ROOT / 'datasets/train.csv'
DEFAULT_TEST = ROOT / 'datasets/test_formatted.csv'
DEFAULT_CONFIG = ROOT / 'experiments/abstracts.json'
DEFAULT_OUT = ROOT / 'artifacts/goal3/metadata-audit.json'
DEFAULT_CORPUS = ROOT / 'artifacts/goal3/metadata-recovered.json'
DEFAULT_ABOUTNESS = ROOT / 'artifacts/goal3/openalex-aboutness.json'
DEFAULT_REFERENCE_CACHE = ROOT / 'artifacts/goal3/references.json'
DEFAULT_S2_FILES = (
    ROOT / 'artifacts/goal3/graph-probe.json',
    ROOT / 'artifacts/goal3/graph-probe2.json',
)
DEFAULT_S2_DIRS = (ROOT / 'artifacts/goal3/reference-shards',)
HISTORY_ROOT = ROOT / 'artifacts/change05'
S2_CLAIM_PATH = ROOT / 'experiments/goal-round2.md'

OPENALEX_LICENSE = 'CC0 for OpenAlex metadata'
OPENALEX_RIGHTS = (
    'OpenAlex metadata is treated as CC0. Abstract text rights are not assumed; '
    'the frozen package is for reproducible course research and redistribution '
    'limits are recorded.')
S2_LICENSE = (
    'No license file is stored with the local cache; the Semantic Scholar API '
    'terms apply to the original responses.')
S2_URL = 'https://api.semanticscholar.org/graph/v1/paper/batch'


class RecoveryError(ValueError):
    """Invalid snapshot, cache or metadata input for this audit."""


@dataclass(frozen=True)
class SourceUnit:
    """One verified response unit and the public source that supplied it."""

    source_id: str
    kind: str
    path: Path
    file_sha256: str
    unit: dict
    license: str
    source_url: str

    @property
    def query_key(self) -> str:
        return self.unit.get('query_key') or self.unit.get('query', {}).get(
            'query_key') or self.path.stem


@dataclass(frozen=True)
class CandidateRecord:
    """A source work projected through the accepted candidate API."""

    candidate: dict
    work: dict
    source: SourceUnit


@dataclass(frozen=True)
class SnapshotSource:
    directory: Path
    index: dict
    manifest: dict
    units: tuple[SourceUnit, ...]
    records: tuple[dict, ...]
    descriptor: dict


def _display(path: Path | str) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except (ValueError, OSError):
        return str(path)


def _sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fingerprint(value: Any) -> str:
    return fingerprint(value)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path | str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecoveryError(f'cannot read JSON {path}: {exc}') from exc


def load_metadata_papers(path: Path | str, training: bool) -> tuple[data.Paper, ...]:
    """Load six metadata fields only; the training ``Label`` column is ignored.

    ``data.parse_papers(training=True)`` validates and materializes labels.  This
    audit must not even parse them, so the CSV is read with the same strict row
    rules and only the six metadata columns are projected.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding='utf-8')
    except OSError as exc:
        raise RecoveryError(f'cannot read dataset {path}: {exc}') from exc
    columns = (*data.COLUMNS, 'Label') if training else data.COLUMNS
    rows = data.read_rows(text, columns, str(path))
    data.unique_ids(rows, str(path))
    papers = []
    for number, row in enumerate(rows, 2):
        where = f'{path}: record {number}'
        for field in ('title', 'venue'):
            if not isinstance(row[field], str) or not row[field].strip():
                raise RecoveryError(f'{where}: empty {field}')
        year = data.integer(row['year'], 'year', where)
        authors = row['authors'] if row['authors'].strip() else ''
        papers.append(data.Paper(
            row['id'], row['title'], row['venue'], year, authors, row['doi']))
    return tuple(papers)


def load_dataset_metadata(train_path: Path, test_path: Path) -> tuple[
        dict[str, tuple[str, data.Paper]], dict]:
    train = load_metadata_papers(train_path, training=True)
    test = load_metadata_papers(test_path, training=False)
    if len(train) != 2494 or len(test) != 596:
        raise RecoveryError(
            f'unexpected dataset counts train={len(train)} test={len(test)}')
    ids = {paper.id for paper in train}
    if ids & {paper.id for paper in test}:
        raise RecoveryError('train/test IDs overlap')
    by_id: dict[str, tuple[str, data.Paper]] = {}
    for paper in train:
        by_id[paper.id] = ('train', paper)
    for paper in test:
        by_id[paper.id] = ('test', paper)
    checksums = {'train': _sha256(train_path), 'test': _sha256(test_path)}
    return by_id, checksums


def _count_map(values: Iterable[Any]) -> dict[str, int]:
    counter = Counter('none' if value is None else str(value) for value in values)
    return dict(sorted(counter.items()))


def _cell(records: list[dict]) -> dict:
    papers = len(records)
    usable = sum(bool(record.get('usable_abstract')) for record in records)
    missing = papers - usable
    return {
        'papers': papers,
        'usable': usable,
        'missing': missing,
        'usable_fraction': (usable / papers) if papers else None,
        'usable_percent': (100.0 * usable / papers) if papers else None,
        'missing_fraction': (missing / papers) if papers else None,
        'missing_percent': (100.0 * missing / papers) if papers else None,
    }


def _coverage_cells(records: list[dict], key) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[str(key(record))].append(record)
    return {name: _cell(grouped[name]) for name in sorted(grouped)}


def _nested_coverage_cells(records: list[dict], first, second) -> dict:
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        grouped[str(first(record))][str(second(record))].append(record)
    return {
        outer: {inner: _cell(grouped[outer][inner]) for inner in sorted(grouped[outer])}
        for outer in sorted(grouped)
    }


def _prior_state(record: dict) -> str:
    if record.get('usable_abstract'):
        return 'covered'
    if record.get('quarantine'):
        return 'source_quarantined'
    if record.get('match_status') == 'deferred' or record.get(
            'content_status') == 'not_attempted':
        return 'unqueried'
    content = record.get('content_status')
    mapping = {
        'no_abstract': 'source_has_no_abstract',
        'invalid_abstract': 'source_invalid_abstract',
        'too_short': 'source_too_short',
        'placeholder': 'source_placeholder',
        'title_copy': 'source_title_copy',
        'quarantined': 'source_quarantined',
    }
    if record.get('match_status') == 'confirmed' or record.get('accepted_work_id'):
        return mapping.get(content, 'source_unknown')
    return 'source_unknown'


def _title_key(title: str) -> str:
    """Match the accepted matcher's HTML-decode + normalization for filtering."""
    try:
        return normalize_title(title)
    except EnrichmentError:
        return ''


def _paper_payload(paper: data.Paper) -> dict:
    return {
        'id': paper.id,
        'title': paper.title,
        'venue': paper.venue,
        'year': paper.year,
        'authors': paper.authors,
        'doi': paper.doi,
    }


def _record_payload(record: dict) -> dict:
    return {key: record.get(key) for key in (
        'id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset')}


def _pending_row(record: dict) -> dict:
    row = _record_payload(record)
    row.update({
        'match_status': record.get('match_status'),
        'content_status': record.get('content_status'),
        'raw_content_status': record.get('raw_content_status'),
        'match_failure_reason': record.get('match_failure_reason'),
        'content_failure_reason': record.get('content_failure_reason'),
        'accepted_work_id': record.get('accepted_work_id'),
        'confidence_class': record.get('confidence_class'),
        'competing_work_ids': record.get('competing_work_ids') or [],
        'quarantine': record.get('quarantine'),
        'prior_state': _prior_state(record),
    })
    return row


def _numeric_comparison(covered: list[float], missing: list[float]) -> dict:
    if not covered or not missing:
        return {'covered_mean': None, 'missing_mean': None,
                'standardized_mean_difference': None}
    covered_mean = fmean(covered)
    missing_mean = fmean(missing)
    denominator = ((pstdev(covered) ** 2 + pstdev(missing) ** 2) / 2) ** 0.5
    smd = (covered_mean - missing_mean) / denominator if denominator else None
    return {
        'covered_mean': covered_mean,
        'missing_mean': missing_mean,
        'standardized_mean_difference': smd,
    }


def _comparison_by(records: list[dict], extractor) -> dict:
    covered = [float(extractor(record)) for record in records
               if record.get('usable_abstract')]
    missing = [float(extractor(record)) for record in records
               if not record.get('usable_abstract')]
    return _numeric_comparison(covered, missing)


def _composition(records: list[dict], key) -> dict:
    covered = Counter(str(key(record)) for record in records
                      if record.get('usable_abstract'))
    missing = Counter(str(key(record)) for record in records
                      if not record.get('usable_abstract'))
    covered_n = sum(covered.values())
    missing_n = sum(missing.values())
    result = {}
    for name in sorted(set(covered) | set(missing)):
        covered_share = covered[name] / covered_n if covered_n else None
        missing_share = missing[name] / missing_n if missing_n else None
        result[name] = {
            'covered': covered[name],
            'missing': missing[name],
            'covered_share': covered_share,
            'missing_share': missing_share,
            'share_gap_missing_minus_covered': (
                missing_share - covered_share
                if covered_share is not None and missing_share is not None
                else None),
        }
    return result


def _largest_gaps(records: list[dict]) -> list[dict]:
    overall = _cell(records)['usable_fraction']
    gaps = []
    dimensions = (
        ('dataset', lambda record: record.get('dataset')),
        ('venue', lambda record: record.get('venue')),
        ('year', lambda record: record.get('year')),
        ('venue_year', lambda record: f'{record.get("venue")}:{record.get("year")}'),
    )
    for dimension, key in dimensions:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for record in records:
            grouped[str(key(record))].append(record)
        for name, subset in grouped.items():
            fraction = _cell(subset)['usable_fraction']
            if fraction is None or overall is None:
                continue
            gaps.append({
                'dimension': dimension,
                'stratum': name,
                'papers': len(subset),
                'usable': sum(bool(r.get('usable_abstract')) for r in subset),
                'usable_fraction': fraction,
                'gap_vs_overall': fraction - overall,
            })
    gaps.sort(key=lambda item: (-abs(item['gap_vs_overall']), -item['papers'],
                                item['dimension'], item['stratum']))
    return gaps[:24]


def baseline_coverage(records: list[dict]) -> dict:
    return {
        'overall': _cell(records),
        'by_dataset': _coverage_cells(records, lambda r: r.get('dataset')),
        'by_venue': _coverage_cells(records, lambda r: r.get('venue')),
        'by_year': _coverage_cells(records, lambda r: r.get('year')),
        'by_match_status': _coverage_cells(records, lambda r: r.get('match_status')),
        'by_content_status': _coverage_cells(records, lambda r: r.get('content_status')),
        'by_confidence_class': _coverage_cells(
            records, lambda r: r.get('confidence_class') or 'none'),
        'by_venue_year': _nested_coverage_cells(
            records, lambda r: r.get('venue'), lambda r: r.get('year')),
    }


def baseline_statuses(records: list[dict]) -> dict:
    return {
        'match_status_counts': _count_map(r.get('match_status') for r in records),
        'content_status_counts': _count_map(r.get('content_status') for r in records),
        'raw_content_status_counts': _count_map(
            r.get('raw_content_status') for r in records),
        'match_failure_reason_counts': _count_map(
            r.get('match_failure_reason') for r in records),
        'content_failure_reason_counts': _count_map(
            r.get('content_failure_reason') for r in records),
        'confidence_class_counts': _count_map(
            r.get('confidence_class') for r in records),
        'not_attempted_papers': sum(
            r.get('content_status') == 'not_attempted' for r in records),
        'deferred_papers': sum(
            r.get('match_status') == 'deferred' for r in records),
        'quarantined_papers': sum(bool(r.get('quarantine')) for r in records),
    }


def missingness_analysis(records: list[dict]) -> dict:
    """Descriptive coverage bias only; no performance or causal claim."""
    compared = {
        'title_tokens': lambda r: len(str(r.get('title') or '').split()),
        'title_characters': lambda r: len(str(r.get('title') or '')),
        'authors_count': lambda r: len(split_authors(r.get('authors') or '')),
        'year': lambda r: int(r.get('year')),
        'doi_valid': lambda r: 1.0 if normalize_doi(r.get('doi') or '')['valid'] else 0.0,
        'authors_missing': lambda r: 1.0 if not str(r.get('authors') or '').strip() else 0.0,
    }
    return {
        'labels_used': False,
        'definition': (
            'Covered means usable_abstract is true; missing means every other '
            'baseline row. Figures describe metadata missingness, not model '
            'performance, and do not establish a causal effect.'),
        'covered_vs_missing': {
            name: _comparison_by(records, extractor)
            for name, extractor in compared.items()
        },
        'composition': {
            'dataset': _composition(records, lambda r: r.get('dataset')),
            'venue': _composition(records, lambda r: r.get('venue')),
            'year': _composition(records, lambda r: r.get('year')),
            'match_status': _composition(records, lambda r: r.get('match_status')),
        },
        'largest_usable_fraction_gaps': _largest_gaps(records),
        'stratified_missingness': {
            'by_venue': _coverage_cells(records, lambda r: r.get('venue')),
            'by_year': _coverage_cells(records, lambda r: r.get('year')),
            'by_venue_year': _nested_coverage_cells(
                records, lambda r: r.get('venue'), lambda r: r.get('year')),
        },
        'evaluation_note': (
            'If enriched text is evaluated, stratify by venue, year and baseline '
            'coverage because missingness is strongly non-random across these '
            'strata.'),
    }


def _verify_unit(unit: dict, path: Path) -> None:
    if not isinstance(unit, dict) or unit.get('kind') != 'openalex-response-unit':
        raise RecoveryError(f'not an OpenAlex response unit: {path}')
    if unit.get('schema_version') != 1:
        raise RecoveryError(f'unsupported response unit schema: {path}')
    if unit.get('checksum') != unit_checksum(unit):
        raise RecoveryError(f'corrupt response unit checksum: {path}')
    body = unit.get('body_text')
    if not isinstance(body, str):
        raise RecoveryError(f'response unit has no text body: {path}')
    if hashlib.sha256(body.encode('utf-8')).hexdigest() != unit.get('body_sha256'):
        raise RecoveryError(f'response body checksum drift: {path}')
    if unit.get('status') not in (200, 404):
        raise RecoveryError(f'unsupported response status: {path}')


def _source_unit(source_id: str, kind: str, path: Path, unit: dict,
                 license: str, source_url: str) -> SourceUnit:
    _verify_unit(unit, path)
    return SourceUnit(source_id, kind, path, _sha256(path), unit, license,
                      source_url)


def _snapshot_descriptor(directory: Path, index: dict,
                         units: tuple[SourceUnit, ...]) -> dict:
    attribution_path = directory / 'attribution.json'
    attribution = _load_json(attribution_path) if attribution_path.is_file() else {}
    files = {}
    for name in ('papers.jsonl', 'manifest.json', 'index.json', 'inventory.json',
                 'route_status.json', 'attribution.json', 'README.md'):
        path = directory / name
        if path.is_file():
            files[name] = _sha256(path)
    retrieved = sorted(str(unit.unit.get('retrieved_utc'))
                       for unit in units if unit.unit.get('retrieved_utc'))
    return {
        'source_id': f'openalex-frozen-snapshot:{_display(directory)}',
        'kind': 'openalex-frozen-snapshot',
        'path': _display(directory),
        'license': attribution.get('metadata_license') or OPENALEX_LICENSE,
        'rights': attribution.get('rights') or OPENALEX_RIGHTS,
        'source_url': 'https://openalex.org/',
        'retrieved_utc': {
            'min': retrieved[0] if retrieved else None,
            'max': retrieved[-1] if retrieved else None,
        },
        'files': files,
        'index_sha256': files.get('index.json'),
        'manifest_sha256': files.get('manifest.json'),
        'papers_sha256': files.get('papers.jsonl'),
        'response_inventory_sha256': index.get('response_inventory_sha256'),
        'config_sha256': index.get('config_sha256'),
        'manifest_fingerprint': index.get('manifest_fingerprint'),
        'response_units': len(units),
        'abstract_fields_present': True,
        'usable_for_abstract_recovery': True,
        'loaded': True,
        'new_query_keys': [],
        'notes': [],
    }


def _verify_snapshot_papers(directory: Path, index: dict) -> tuple[dict, tuple[dict, ...]]:
    manifest_path = directory / index['manifest_path']
    manifest = _load_json(manifest_path)
    papers_path = directory / index['papers_path']
    papers_bytes = papers_path.read_bytes()
    if hashlib.sha256(papers_bytes).hexdigest() != index.get('papers_sha256'):
        raise RecoveryError(f'snapshot papers checksum drift: {papers_path}')
    records = []
    for line_number, line in enumerate(
            papers_bytes.decode('utf-8').splitlines(), 1):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RecoveryError(
                f'snapshot papers line {line_number} is invalid: {exc}') from exc
    manifest_papers = manifest.get('papers')
    if not isinstance(manifest_papers, list):
        raise RecoveryError('snapshot manifest has no papers list')
    if len(records) != len(manifest_papers):
        raise RecoveryError('snapshot papers/manifest length mismatch')
    manifest_by_id = {}
    for paper in manifest_papers:
        if not isinstance(paper, dict) or not isinstance(paper.get('id'), str):
            raise RecoveryError('snapshot manifest paper is invalid')
        manifest_by_id[paper['id']] = paper
    if len(manifest_by_id) != len(manifest_papers):
        raise RecoveryError('snapshot manifest has duplicate IDs')
    if set(manifest_by_id) != {record.get('id') for record in records}:
        raise RecoveryError('snapshot papers and manifest IDs differ')
    for record in records:
        if not isinstance(record, dict):
            raise RecoveryError('snapshot paper row is not an object')
        manifest_paper = manifest_by_id[record['id']]
        for field in ('id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset'):
            if record.get(field) != manifest_paper.get(field):
                raise RecoveryError(
                    f'snapshot metadata drift for {record["id"]}: {field}')
    return manifest, tuple(records)


def read_snapshot_source(path: Path | str) -> SnapshotSource:
    directory = Path(path)
    index_path = directory if directory.name == 'index.json' else directory / 'index.json'
    if not index_path.is_file():
        raise RecoveryError(f'missing snapshot index: {index_path}')
    try:
        source_dir, index, manifest, units_by_key, _, _ = load_snapshot(index_path)
    except (EnrichmentError, OSError, KeyError, TypeError) as exc:
        raise RecoveryError(f'cannot verify snapshot {index_path}: {exc}') from exc
    manifest, records = _verify_snapshot_papers(source_dir, index)
    index_by_key = {entry['query_key']: entry
                    for entry in index['response_units']}
    source_units = []
    for query_key, unit in units_by_key.items():
        entry = index_by_key[query_key]
        path = source_dir / entry['path']
        source_units.append(_source_unit(
            f'openalex-frozen-snapshot:{_display(source_dir)}',
            'openalex-frozen-snapshot-unit', path, unit,
            OPENALEX_LICENSE, 'https://openalex.org/'))
    source_units.sort(key=lambda item: item.query_key)
    descriptor = _snapshot_descriptor(
        source_dir, index, tuple(source_units))
    return SnapshotSource(source_dir, index, manifest, tuple(source_units),
                          records, descriptor)


def _unit_directory_descriptor(directory: Path, units: tuple[SourceUnit, ...],
                               source_id: str, kind: str) -> dict:
    files = {item.path.name: item.file_sha256 for item in units}
    retrieved = sorted(str(item.unit.get('retrieved_utc'))
                       for item in units if item.unit.get('retrieved_utc'))
    return {
        'source_id': source_id,
        'kind': kind,
        'path': _display(directory),
        'license': OPENALEX_LICENSE,
        'rights': OPENALEX_RIGHTS,
        'source_url': 'https://openalex.org/',
        'retrieved_utc': {
            'min': retrieved[0] if retrieved else None,
            'max': retrieved[-1] if retrieved else None,
        },
        'files': files,
        'sha256': _fingerprint(files),
        'response_units': len(units),
        'abstract_fields_present': True,
        'usable_for_abstract_recovery': True,
        'loaded': True,
        'new_query_keys': [],
        'notes': [],
    }


def load_unit_directory(path: Path | str, source_id: str | None = None,
                        kind: str = 'openalex-response-directory') -> tuple[
                            tuple[SourceUnit, ...], dict]:
    directory = Path(path)
    files = sorted(directory.glob('*.json'))
    if not files:
        raise RecoveryError(f'no response units under {directory}')
    source_id = source_id or f'openalex-cache:{_display(directory)}'
    units = []
    for file_path in files:
        unit = _load_json(file_path)
        units.append(_source_unit(source_id, kind, file_path, unit,
                                  OPENALEX_LICENSE, 'https://openalex.org/'))
    descriptor = _unit_directory_descriptor(directory, tuple(units), source_id, kind)
    return tuple(units), descriptor


def historical_sources(primary_keys: set[str],
                       primary_directory: Path | None = None) -> list[dict]:
    """Describe known older caches without silently treating them as new text."""
    descriptors = []
    if not HISTORY_ROOT.is_dir():
        return descriptors
    primary_directory = (Path(primary_directory).resolve()
                         if primary_directory is not None else None)
    for index_path in sorted(HISTORY_ROOT.glob('*/snapshot/index.json')):
        directory = index_path.parent
        if primary_directory is not None and directory.resolve() == primary_directory:
            continue
        try:
            index = _load_json(index_path)
            keys = {entry['query_key'] for entry in index.get('response_units', [])}
            new_keys = sorted(keys - primary_keys)
            descriptors.append({
                'source_id': f'openalex-historical-snapshot:{_display(directory)}',
                'kind': 'openalex-historical-snapshot',
                'path': _display(directory),
                'license': OPENALEX_LICENSE,
                'rights': OPENALEX_RIGHTS,
                'source_url': 'https://openalex.org/',
                'index_sha256': _sha256(index_path),
                'response_units': len(keys),
                'abstract_fields_present': True,
                'usable_for_abstract_recovery': bool(new_keys),
                'loaded': False,
                'new_query_keys': new_keys,
                'notes': (
                    ['has query keys absent from the primary snapshot; pass '
                     '--cache-root to include it'] if new_keys else
                    ['no query keys absent from the primary snapshot; not re-read']),
            })
        except (OSError, RecoveryError, KeyError, TypeError, AttributeError) as exc:
            descriptors.append({
                'source_id': f'openalex-historical-snapshot:{_display(directory)}',
                'kind': 'openalex-historical-snapshot',
                'path': _display(directory),
                'license': OPENALEX_LICENSE,
                'rights': OPENALEX_RIGHTS,
                'source_url': 'https://openalex.org/',
                'response_units': None,
                'abstract_fields_present': True,
                'usable_for_abstract_recovery': False,
                'loaded': False,
                'new_query_keys': [],
                'notes': [f'unreadable historical index: {exc}'],
            })
    for responses_dir in sorted(HISTORY_ROOT.glob('*/acquisition/responses')):
        try:
            keys = {path.stem for path in responses_dir.glob('*.json')}
            new_keys = sorted(keys - primary_keys)
            descriptors.append({
                'source_id': f'openalex-historical-responses:{_display(responses_dir)}',
                'kind': 'openalex-historical-response-directory',
                'path': _display(responses_dir),
                'license': OPENALEX_LICENSE,
                'rights': OPENALEX_RIGHTS,
                'source_url': 'https://openalex.org/',
                'response_units': len(keys),
                'abstract_fields_present': True,
                'usable_for_abstract_recovery': bool(new_keys),
                'loaded': False,
                'new_query_keys': new_keys,
                'notes': (
                    ['has query keys absent from the primary snapshot; pass '
                     '--cache-root to include it'] if new_keys else
                    ['no query keys absent from the primary snapshot; not re-read']),
            })
        except OSError as exc:
            descriptors.append({
                'source_id': f'openalex-historical-responses:{_display(responses_dir)}',
                'kind': 'openalex-historical-response-directory',
                'path': _display(responses_dir),
                'license': OPENALEX_LICENSE,
                'rights': OPENALEX_RIGHTS,
                'source_url': 'https://openalex.org/',
                'response_units': None,
                'abstract_fields_present': True,
                'usable_for_abstract_recovery': False,
                'loaded': False,
                'new_query_keys': [],
                'notes': [f'unreadable historical cache: {exc}'],
            })
    return descriptors


def s2_provenance(extra_paths: Iterable[Path] = ()) -> dict:
    files = [path for path in DEFAULT_S2_FILES if path.is_file()]
    for directory in DEFAULT_S2_DIRS:
        if directory.is_dir():
            files.extend(sorted(directory.rglob('*.json')))
    for path in extra_paths:
        path = Path(path)
        if path.is_dir():
            files.extend(sorted(path.rglob('*.json')))
        elif path.is_file():
            files.append(path)
    seen = set()
    descriptors = []
    unique_ids: set[str] = set()
    abstract_fields: set[str] = set()
    observed_fields: set[str] = set()
    for path in files:
        if path.resolve() in seen:
            continue
        seen.add(path.resolve())
        try:
            document = _load_json(path)
            records = document if isinstance(document, list) else document.get(
                'records', [])
            if not isinstance(records, list):
                records = []
            fields = sorted({field for record in records
                             if isinstance(record, dict) for field in record})
            observed_fields.update(fields)
            abstract_fields.update(
                field for field in fields
                if 'abstract' in field.casefold() or 'tldr' in field.casefold())
            for record in records:
                if isinstance(record, dict) and isinstance(record.get('paperId'), str):
                    unique_ids.add(record['paperId'])
            source_url = (document.get('url') if isinstance(document, dict)
                          and isinstance(document.get('url'), str) else S2_URL)
            descriptors.append({
                'source_id': f'semantic-scholar-cache:{_display(path)}',
                'kind': 'semantic-scholar-batch-metadata',
                'path': _display(path),
                'license': S2_LICENSE,
                'source_url': source_url,
                'sha256': _sha256(path),
                'records': len(records),
                'fields': fields,
                'abstract_fields_present': any(
                    'abstract' in field.casefold() or 'tldr' in field.casefold()
                    for field in fields),
                'usable_for_abstract_recovery': False,
                'loaded': True,
                'retrieved_utc': None,
                'file_mtime_utc': datetime.fromtimestamp(
                    path.stat().st_mtime, timezone.utc).isoformat(),
                'notes': ['local fields contain no abstract/tldr text'],
            })
        except (OSError, RecoveryError, TypeError, AttributeError) as exc:
            descriptors.append({
                'source_id': f'semantic-scholar-cache:{_display(path)}',
                'kind': 'semantic-scholar-batch-metadata',
                'path': _display(path),
                'license': S2_LICENSE,
                'source_url': S2_URL,
                'sha256': None,
                'records': None,
                'fields': [],
                'abstract_fields_present': False,
                'usable_for_abstract_recovery': False,
                'loaded': False,
                'retrieved_utc': None,
                'notes': [f'unreadable S2 cache: {exc}'],
            })
    claim = None
    if S2_CLAIM_PATH.is_file():
        try:
            lines = S2_CLAIM_PATH.read_text(encoding='utf-8').splitlines()
            for number, line in enumerate(lines, 1):
                if 'Semantic Scholar batch metadata' in line:
                    claim_text = line.strip()
                    if number < len(lines):
                        claim_text += ' ' + lines[number].strip()
                    claim = {
                        'file': _display(S2_CLAIM_PATH),
                        'sha256': _sha256(S2_CLAIM_PATH),
                        'line': number,
                        'text': claim_text,
                        'claimed_matched_ids': 3047,
                        'claimed_supplied_ids': 3063,
                    }
                    break
        except OSError:
            claim = None
    raw_batch_located = bool(abstract_fields) or len(unique_ids) >= 3047
    return {
        'claim': claim,
        'sources': descriptors,
        'local_unique_paper_ids': len(unique_ids),
        'observed_fields': sorted(observed_fields),
        'abstract_or_tldr_fields_present': bool(abstract_fields),
        'raw_batch_metadata_cache_located': raw_batch_located,
        'notes': (
            ['S2 identity matches are not abstract coverage and are not used to '
             'accept OpenAlex text.']
            if raw_batch_located else
            ['The local S2 files are small title/year/authors/references probes, '
             'not the 3,047-ID batch metadata cache described in the goal-round2 '
             'log; that raw cache is not present in the audited paths.',
             'S2 identity matches are not abstract coverage and are not used to '
             'accept OpenAlex text.']),
    }


def aboutness_provenance(path: Path = DEFAULT_ABOUTNESS) -> dict | None:
    if not path.is_file():
        return None
    document = _load_json(path)
    topics = document.get('topics-keywords')
    if not isinstance(topics, dict):
        topics = document.get('topics_keywords', {})
    concepts = document.get('concepts', {})
    topics = topics if isinstance(topics, dict) else {}
    concepts = concepts if isinstance(concepts, dict) else {}
    return {
        'source_id': f'openalex-aboutness:{_display(path)}',
        'kind': 'openalex-topics-keywords-metadata',
        'path': _display(path),
        'license': 'CC0 for OpenAlex metadata',
        'source_url': 'https://openalex.org/',
        'sha256': _sha256(path),
        'records': len(topics),
        'topics_keywords_nonempty': sum(bool(values) for values in topics.values()),
        'topics_keywords_coverage_fraction': (
            (sum(bool(values) for values in topics.values()) / len(topics))
            if topics else None),
        'concepts_nonempty': sum(bool(values) for values in concepts.values()),
        'abstract_fields_present': False,
        'usable_for_abstract_recovery': False,
        'loaded': True,
        'retrieved_utc': None,
        'notes': ['published Topics/Keywords are approved metadata, not abstracts; '
                  'no paid text tagging was requested'],
    }


def reference_cache_provenance(path: Path = DEFAULT_REFERENCE_CACHE) -> dict | None:
    if not path.is_file():
        return None
    document = _load_json(path)
    if not isinstance(document, dict):
        return None
    identities = document.get('identities', {})
    queries = document.get('queries', [])
    selected = document.get('selected_responses', {})
    return {
        'source_id': f'openalex-reference-identity:{_display(path)}',
        'kind': 'openalex-reference-identity-cache',
        'path': _display(path),
        'license': document.get('license') or OPENALEX_LICENSE,
        'source_url': document.get('source_url') or 'https://openalex.org/',
        'sha256': _sha256(path),
        'records': len(queries) if isinstance(queries, list) else None,
        'identities': len(identities) if isinstance(identities, dict) else None,
        'selected_responses': (len(selected) if isinstance(selected, dict) else None),
        'abstract_fields_present': False,
        'usable_for_abstract_recovery': False,
        'loaded': True,
        'retrieved_utc': None,
        'notes': ['identity/reference cache derived from the frozen snapshot; '
                  'it contains no abstract text'],
    }


def _unit_evidence(record: CandidateRecord) -> dict:
    unit = record.source.unit
    query = unit.get('query') if isinstance(unit.get('query'), dict) else {}
    count = unit.get('count')
    if not isinstance(count, int):
        count = 0
    return {
        'route': query.get('route') or 'unknown',
        'status': 'ok',
        'truncated': bool(unit.get('truncated')),
        'count': count,
    }


def _candidate_rank(record: CandidateRecord) -> tuple:
    return (
        bool(record.work.get('abstract_inverted_index')),
        str(record.source.unit.get('retrieved_utc') or ''),
        record.source.source_id,
        record.source.path.name,
    )


def _dedupe_candidates(records: Iterable[CandidateRecord]) -> list[CandidateRecord]:
    by_work: dict[str, list[CandidateRecord]] = defaultdict(list)
    for record in records:
        work_id = record.candidate.get('work_id')
        if work_id:
            by_work[str(work_id)].append(record)
    return [max(by_work[work_id], key=_candidate_rank)
            for work_id in sorted(by_work)]


def build_candidate_catalog(units: Iterable[SourceUnit]) -> tuple[
        dict[str, list[CandidateRecord]], dict]:
    """Index existing response works by exact normalized title."""
    by_work: dict[str, list[CandidateRecord]] = defaultdict(list)
    abstract_works: set[str] = set()
    stats = Counter()
    for source in units:
        if source.unit.get('status') != 200:
            stats['non_200_units'] += 1
            continue
        try:
            body = json.loads(source.unit.get('body_text') or '{}')
        except (json.JSONDecodeError, TypeError):
            stats['invalid_units'] += 1
            continue
        if not isinstance(body, dict):
            stats['invalid_units'] += 1
            continue
        works = body.get('results')
        if not isinstance(works, list):
            works = [body] if body.get('id') else []
        for work in works:
            if not isinstance(work, dict) or not work.get('id'):
                stats['skipped_works'] += 1
                continue
            try:
                candidate = candidate_from_work(work)
            except (EnrichmentError, TypeError, AttributeError, KeyError):
                stats['invalid_works'] += 1
                continue
            if not candidate.get('work_id'):
                stats['skipped_works'] += 1
                continue
            by_work[str(candidate['work_id'])].append(
                CandidateRecord(candidate, work, source))
            if work.get('abstract_inverted_index'):
                abstract_works.add(str(candidate['work_id']))
    by_title: dict[str, list[CandidateRecord]] = defaultdict(list)
    for work_id in sorted(by_work):
        best = max(by_work[work_id], key=_candidate_rank)
        title = best.candidate.get('normalized_title')
        if title:
            by_title[title].append(best)
    stats['unique_works'] = len(by_work)
    stats['works_with_abstract'] = len(abstract_works)
    stats['title_groups'] = len(by_title)
    return {title: sorted(records, key=lambda item: item.candidate['work_id'])
            for title, records in by_title.items()}, dict(stats)


def _candidate_summary(record: CandidateRecord, decision: dict | None) -> dict:
    candidate = record.candidate
    evidence = None
    if decision is not None:
        for item in decision.get('candidates', []):
            if item.get('work_id') == candidate.get('work_id'):
                evidence = item.get('evidence')
                break
    return {
        'work_id': candidate.get('work_id'),
        'title': candidate.get('title'),
        'year': candidate.get('year'),
        'doi': candidate.get('doi'),
        'has_abstract': bool(record.work.get('abstract_inverted_index')),
        'eligible': bool((evidence or {}).get('eligible')),
        'reason': (evidence or {}).get('reason'),
        'source_id': record.source.source_id,
        'source_file': _display(record.source.path),
        'source_query_key': record.source.query_key,
    }


def recover_from_candidates(paper: dict, candidates: Iterable[CandidateRecord],
                            config: dict) -> dict:
    """Apply the existing accepted match and content gates to source works."""
    deduped = _dedupe_candidates(candidates)
    if not deduped:
        return {
            'status': 'not_recovered',
            'reason': 'no-exact-title-candidate-in-existing-responses',
            'match_status': 'no-match',
            'failure_reason': 'no-exact-title-candidate',
            'matched_work_id': None,
            'confidence_class': None,
            'evidence': None,
            'competing_work_ids': [],
            'candidates': [],
            'content_attempts': [],
            'record': None,
            'reconstruction': None,
        }
    candidate_values = []
    evidence = []
    for record in deduped:
        value = dict(record.candidate)
        value['routes'] = [_unit_evidence(record)['route']]
        candidate_values.append(value)
        evidence.append(_unit_evidence(record))
    decision = evaluate_candidates(paper, candidate_values, evidence, config)
    summaries = [_candidate_summary(record, decision) for record in deduped]
    base = {
        'match_status': decision.get('match_status'),
        'failure_reason': decision.get('failure_reason'),
        'matched_work_id': decision.get('accepted_work_id'),
        'confidence_class': decision.get('confidence_class'),
        'evidence': decision.get('evidence'),
        'competing_work_ids': decision.get('competing_work_ids') or [],
        'candidates': summaries,
        'content_attempts': [],
        'record': None,
        'reconstruction': None,
    }
    if decision.get('match_status') != 'confirmed':
        reason = decision.get('failure_reason') or decision.get('match_status')
        if decision.get('match_status') == 'ambiguous':
            reason = 'ambiguous-multiple-eligible-candidates'
        return {'status': 'not_recovered', 'reason': reason, **base}
    work_id = decision.get('accepted_work_id')
    accepted = [record for record in deduped
                if record.candidate.get('work_id') == work_id]
    attempts = []
    for record in sorted(accepted, key=_candidate_rank, reverse=True):
        index = record.work.get('abstract_inverted_index')
        if index is None:
            attempts.append({'source_file': _display(record.source.path),
                             'status': 'no_abstract',
                             'reason': 'null-inverted-index'})
            continue
        parsed = reconstruct(index, config)
        if parsed.get('status') != 'reconstructed':
            attempts.append({'source_file': _display(record.source.path),
                             'status': parsed.get('status'),
                             'reason': parsed.get('reason')})
            continue
        screened = screen_content(paper['title'], parsed['abstract_text'], config)
        if screened.get('content_status') != 'usable':
            attempts.append({'source_file': _display(record.source.path),
                             'status': screened.get('content_status'),
                             'reason': screened.get('reason'),
                             'abstract_sha256': exact_fingerprint(
                                 parsed['abstract_text'])})
            continue
        return {
            'status': 'recovered',
            'reason': 'recovered-confirmed-existing-response',
            **base,
            'record': record,
            'reconstruction': parsed,
            'content_attempts': attempts,
        }
    if not any(attempt.get('status') != 'no_abstract' for attempt in attempts):
        return {
            'status': 'not_recovered',
            'reason': 'source-has-no-abstract',
            **base,
            'content_attempts': attempts,
        }
    first = next(attempt for attempt in attempts
                 if attempt.get('status') != 'no_abstract')
    reason = f'content-gate:{first.get("status")}:{first.get("reason")}'
    return {
        'status': 'rejected',
        'reason': reason,
        **base,
        'content_attempts': attempts,
    }


def _source_record(record: CandidateRecord) -> dict:
    unit = record.source.unit
    query = unit.get('query') if isinstance(unit.get('query'), dict) else {}
    candidate = record.candidate
    work = record.work
    index = work.get('abstract_inverted_index')
    return {
        'source_id': record.source.source_id,
        'source_kind': record.source.kind,
        'source_path': _display(record.source.path),
        'source_sha256': record.source.file_sha256,
        'response_query_key': record.source.query_key,
        'response_unit_checksum': unit.get('checksum'),
        'response_body_sha256': unit.get('body_sha256'),
        'retrieved_utc': unit.get('retrieved_utc'),
        'request_url': query.get('url'),
        'request_route': query.get('route'),
        'request_semantic': query.get('semantic'),
        'license': record.source.license,
        'source_url': record.source.source_url,
        'work': {
            'work_id': candidate.get('work_id'),
            'doi': candidate.get('doi'),
            'doi_input': candidate.get('doi_input'),
            'title': candidate.get('title'),
            'year': candidate.get('year'),
            'authors': candidate.get('authors'),
            'source_names': candidate.get('source_names'),
            'type': candidate.get('type'),
            'record_dates': candidate.get('record_dates'),
            'abstract_index_sha256': _fingerprint(index)
            if isinstance(index, dict) else None,
        },
    }


def _baseline_text_index(records: list[dict]) -> dict[str, list[tuple[str, str]]]:
    index: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for record in records:
        if not record.get('usable_abstract'):
            continue
        text_hash = record.get('abstract_sha256')
        if text_hash:
            index[text_hash].append(
                (record.get('id'), _title_key(record.get('title') or '')))
    return index


def recover_all(records: list[dict], papers_by_id: dict[str, tuple[str, data.Paper]],
                units: Iterable[SourceUnit], config: dict) -> tuple[dict, dict, dict]:
    """Return (abstracts, decisions, catalog_stats) for every baseline pending row."""
    by_title, catalog_stats = build_candidate_catalog(units)
    baseline_hashes = _baseline_text_index(records)
    abstracts: dict[str, dict] = {}
    decisions: dict[str, dict] = {}
    for record in records:
        if record.get('usable_abstract'):
            continue
        paper_id = record.get('id')
        dataset, paper = papers_by_id.get(paper_id, (record.get('dataset'), None))
        if paper is None:
            raise RecoveryError(f'baseline row {paper_id!r} is absent from source data')
        paper_value = _paper_payload(paper)
        decision = {
            'id': paper_id,
            'dataset': dataset,
            'title': paper.title,
            'venue': paper.venue,
            'year': paper.year,
            'authors': paper.authors,
            'doi': paper.doi,
            'prior_state': _prior_state(record),
            'baseline': {
                'match_status': record.get('match_status'),
                'content_status': record.get('content_status'),
                'raw_content_status': record.get('raw_content_status'),
                'match_failure_reason': record.get('match_failure_reason'),
                'content_failure_reason': record.get('content_failure_reason'),
                'accepted_work_id': record.get('accepted_work_id'),
                'confidence_class': record.get('confidence_class'),
                'competing_work_ids': record.get('competing_work_ids') or [],
                'quarantine': record.get('quarantine'),
            },
        }
        if record.get('quarantine'):
            decisions[paper_id] = {
                **decision,
                'status': 'rejected',
                'reason': 'baseline-quarantined',
                'matched_work_id': None,
                'confidence_class': None,
                'match_status': record.get('match_status'),
                'failure_reason': 'baseline-quarantined',
                'evidence': None,
                'competing_work_ids': [],
                'candidates': [],
                'content_attempts': [],
            }
            continue
        title_key = _title_key(paper.title)
        outcome = recover_from_candidates(
            paper_value, by_title.get(title_key, []), config)
        decisions[paper_id] = {**decision, **{
            key: value for key, value in outcome.items()
            if key not in ('record', 'reconstruction')}}
        if outcome['status'] == 'recovered':
            source = _source_record(outcome['record'])
            parsed = outcome['reconstruction']
            text = parsed['abstract_text']
            abstracts[paper_id] = {
                'id': paper_id,
                'dataset': dataset,
                'title': paper.title,
                'venue': paper.venue,
                'year': paper.year,
                'authors': paper.authors,
                'doi': paper.doi,
                'usable_abstract': True,
                'abstract_text': text,
                'abstract_sha256': exact_fingerprint(text),
                'abstract_whitespace_sha256': whitespace_fingerprint(text),
                'abstract_token_count': token_count(text),
                'match': {
                    'match_status': outcome['match_status'],
                    'confidence_class': outcome['confidence_class'],
                    'failure_reason': outcome['failure_reason'],
                    'evidence': outcome['evidence'],
                    'matched_work_id': outcome['matched_work_id'],
                    'competing_work_ids': outcome['competing_work_ids'],
                },
                'source': source,
            }
    _apply_reuse_guard(abstracts, decisions, baseline_hashes)
    return abstracts, decisions, catalog_stats


def _apply_reuse_guard(abstracts: dict[str, dict], decisions: dict[str, dict],
                       baseline_hashes: dict[str, list[tuple[str, str]]]) -> None:
    """Reject newly recovered text reused under a different normalized title."""
    by_hash: dict[str, list[str]] = defaultdict(list)
    for paper_id, record in abstracts.items():
        by_hash[record['abstract_sha256']].append(paper_id)
    for text_hash, paper_ids in sorted(by_hash.items()):
        titles = {_title_key(abstracts[paper_id]['title'])
                  for paper_id in paper_ids}
        conflicting = len(titles) > 1
        existing = baseline_hashes.get(text_hash, [])
        if existing:
            recovered_titles = {
                _title_key(abstracts[paper_id]['title'])
                for paper_id in paper_ids}
            if any(title not in recovered_titles for _, title in existing):
                conflicting = True
        if not conflicting:
            continue
        for paper_id in paper_ids:
            del abstracts[paper_id]
            decisions[paper_id].update({
                'status': 'rejected',
                'reason': 'reused-abstract-text-across-different-titles',
                'matched_work_id': None,
                'confidence_class': None,
                'evidence': None,
            })


def _pending_priority(pending: list[dict]) -> dict:
    return {
        'unqueried': [row['id'] for row in pending
                      if row['prior_state'] == 'unqueried'],
        'source_exhausted': [row['id'] for row in pending
                             if row['prior_state'] in (
                                 'source_has_no_abstract', 'source_invalid_abstract',
                                 'source_too_short', 'source_unknown')],
        'source_rejected_text': [row['id'] for row in pending
                                 if row['prior_state'] in (
                                     'source_placeholder', 'source_title_copy',
                                     'source_quarantined')],
    }


def _source_fingerprints(inputs: dict, descriptors: list[dict]) -> dict:
    source_ids = {descriptor.get('source_id'): descriptor.get('sha256')
                  or descriptor.get('index_sha256')
                  or descriptor.get('response_inventory_sha256')
                  for descriptor in descriptors}
    value = {
        'datasets': inputs['datasets'],
        'baseline_snapshot': inputs['baseline_snapshot'],
        'config_sha256': inputs['config']['sha256'],
        'sources': {key: value for key, value in sorted(source_ids.items())
                    if key is not None},
    }
    return {**value, 'combined_sha256': _fingerprint(value)}


def build_audit(records: list[dict], inputs: dict, descriptors: list[dict],
                s2: dict, catalog_stats: dict,
                recovery_summary: dict) -> dict:
    pending = [_pending_row(record) for record in records
               if not record.get('usable_abstract')]
    statuses = baseline_statuses(records)
    coverage = baseline_coverage(records)
    return {
        'schema_version': 1,
        'kind': 'goal metadata coverage audit',
        'labels_included': False,
        'created_utc': _now(),
        'protocol': {
            'name': 'goal-metadata-recovery-v1',
            'labels_used': False,
            'network': 'none',
            'baseline_overwrite': False,
            'matching_policy': 'accepted abstract-match-v1 rules',
            'content_policy': 'accepted reconstruct + screen_content gates',
            'candidate_filter': 'exact normalized title in existing response units',
            'scope': 'baseline rows whose usable_abstract is false',
            'performance_claim': False,
        },
        'inputs': inputs,
        'coverage': coverage,
        'statuses': statuses,
        'missingness': missingness_analysis(records),
        'pending': pending,
        'pending_count': len(pending),
        'pending_priority': _pending_priority(pending),
        'source_provenance': descriptors,
        'source_fingerprints': _source_fingerprints(inputs, descriptors),
        's2_provenance': s2,
        'catalog': catalog_stats,
        'recovery': recovery_summary,
        'limitations': [
            'This audit is label-blind and makes no personal-relevance judgment.',
            'Missingness is descriptive; coverage improvement does not guarantee '
            'ranking performance.',
            'Recovered text is only new usable text from existing public response '
            'units; it never replaces baseline text.',
        ],
    }


def build_corpus(pending: list[dict], abstracts: dict, decisions: dict,
                 inputs: dict, descriptors: list[dict], s2: dict,
                 catalog_stats: dict) -> dict:
    queries = [{key: row[key] for key in (
        'id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset')}
        for row in pending]
    counts = Counter(decision.get('status') for decision in decisions.values())
    prior_counts = Counter(decision.get('prior_state') for decision in decisions.values())
    return {
        'schema_version': 1,
        'kind': 'goal metadata recovered abstracts',
        'labels_included': False,
        'created_utc': _now(),
        'inputs': inputs,
        'recovery_policy': {
            'network': 'none',
            'labels_used': False,
            'baseline_overwrite': False,
            'candidate_discovery': (
                'exact normalized title present in existing OpenAlex response units'),
            'acceptance': (
                'existing abstract-match-v1 evaluate_candidates; ambiguity, '
                'truncation, venue/author contradictions and missing context '
                'remain blocking'),
            'content': (
                'existing invert-index reconstruction and screen_content gates; '
                'placeholder, title-copy, too-short, too-long and invalid records '
                'are rejected'),
            'scope': 'baseline rows lacking usable_abstract only',
        },
        'queries': queries,
        'abstracts': dict(sorted(abstracts.items())),
        'decisions': dict(sorted(decisions.items())),
        'counts': {
            'pending': len(pending),
            'recovered': counts.get('recovered', 0),
            'rejected': counts.get('rejected', 0),
            'not_recovered': counts.get('not_recovered', 0),
            'by_prior_state': dict(sorted(prior_counts.items())),
            'by_dataset': {
                name: sum(1 for decision in decisions.values()
                          if decision.get('dataset') == name
                          and decision.get('status') == 'recovered')
                for name in ('train', 'test')
            },
            'pending_by_dataset': {
                name: sum(1 for row in pending if row.get('dataset') == name)
                for name in ('train', 'test')
            },
        },
        'source_provenance': descriptors,
        's2_provenance': s2,
        'catalog': catalog_stats,
        'limitations': [
            'Only abstracts with verified source identity and passing existing '
            'content gates are included.',
            'The corpus contains no ratings, pseudo-labels or model outputs.',
            'Recovered abstracts remain separate from the frozen baseline and do '
            'not overwrite it.',
        ],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=DEFAULT_SNAPSHOT,
                        help='frozen Change 05 snapshot directory or index.json')
    parser.add_argument('--train', type=Path, default=DEFAULT_TRAIN)
    parser.add_argument('--test-formatted', type=Path, default=DEFAULT_TEST)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT,
                        help='metadata audit JSON output')
    parser.add_argument('--corpus', type=Path, default=DEFAULT_CORPUS,
                        help='separate recovered-abstract corpus JSON output')
    parser.add_argument('--cache-root', type=Path, action='append', default=[],
                        help='additional existing OpenAlex snapshot or response '
                             'directory to verify and include')
    parser.add_argument('--s2-cache', type=Path, action='append', default=[],
                        help='additional local Semantic Scholar metadata cache '
                             'file or directory (provenance only; no abstracts)')
    parser.add_argument('--aboutness', type=Path, default=DEFAULT_ABOUTNESS,
                        help='approved OpenAlex Topics/Keywords artifact for '
                             'provenance only')
    parser.add_argument('--reference-cache', type=Path,
                        default=DEFAULT_REFERENCE_CACHE,
                        help='OpenAlex identity/reference cache for provenance only')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config, config_sha = load_config(args.config)
    except EnrichmentError as exc:
        raise RecoveryError(str(exc)) from exc
    papers_by_id, dataset_checksums = load_dataset_metadata(
        args.train, args.test_formatted)
    snapshot = read_snapshot_source(args.snapshot)
    manifest_checksums = snapshot.manifest.get('dataset_checksums', {})
    expected_test = manifest_checksums.get('test_formatted')
    expected_train = manifest_checksums.get('train_csv')
    if expected_train is not None and expected_train != dataset_checksums['train']:
        raise RecoveryError('train dataset checksum differs from snapshot manifest')
    if expected_test is not None and expected_test != dataset_checksums['test']:
        raise RecoveryError('test dataset checksum differs from snapshot manifest')
    if snapshot.index.get('config_sha256') not in (None, config_sha):
        raise RecoveryError(
            'current abstract-enrichment config differs from the frozen snapshot')
    records = list(snapshot.records)
    if len(records) != 3090:
        raise RecoveryError(f'expected 3,090 baseline papers, got {len(records)}')
    source_ids = {record.get('id') for record in records}
    if len(source_ids) != len(records):
        raise RecoveryError('baseline snapshot contains duplicate IDs')
    if source_ids != set(papers_by_id):
        missing = sorted(set(papers_by_id) - source_ids)[:5]
        extra = sorted(source_ids - set(papers_by_id))[:5]
        raise RecoveryError(
            f'baseline/source ID mismatch missing={missing} extra={extra}')
    for record in records:
        dataset, paper = papers_by_id[record['id']]
        if record.get('dataset') != dataset:
            raise RecoveryError(f'dataset drift for {record["id"]}')
        for key in ('title', 'venue', 'year', 'authors', 'doi'):
            if record.get(key) != getattr(paper, key):
                raise RecoveryError(f'metadata drift for {record["id"]}: {key}')
        if record.get('metadata_fingerprint') != paper_fingerprint(paper):
            raise RecoveryError(
                f'metadata fingerprint drift for {record["id"]}')
    units = list(snapshot.units)
    descriptors = [snapshot.descriptor]
    descriptors.extend(historical_sources(
        {unit.query_key for unit in snapshot.units}, snapshot.directory))
    for path in args.cache_root:
        path = Path(path)
        if (path / 'index.json').is_file() or path.name == 'index.json':
            extra = read_snapshot_source(path)
            units.extend(extra.units)
            descriptors.append(extra.descriptor)
        elif (path / 'responses').is_dir():
            extra_units, descriptor = load_unit_directory(
                path / 'responses',
                source_id=f'openalex-explicit-responses:{_display(path)}')
            units.extend(extra_units)
            descriptors.append(descriptor)
        elif path.is_dir():
            extra_units, descriptor = load_unit_directory(
                path, source_id=f'openalex-explicit-responses:{_display(path)}')
            units.extend(extra_units)
            descriptors.append(descriptor)
        else:
            raise RecoveryError(f'cache root does not exist: {path}')
    s2 = s2_provenance(args.s2_cache)
    aboutness = aboutness_provenance(args.aboutness)
    if aboutness is not None:
        descriptors.append(aboutness)
    reference_cache = reference_cache_provenance(args.reference_cache)
    if reference_cache is not None:
        descriptors.append(reference_cache)
    descriptors.extend(s2.get('sources', []))
    inputs = {
        'datasets': {
            'train': {'path': _display(args.train),
                      'sha256': dataset_checksums['train']},
            'test': {'path': _display(args.test_formatted),
                     'sha256': dataset_checksums['test']},
        },
        'baseline_snapshot': {
            'directory': _display(snapshot.directory),
            'papers_path': _display(snapshot.directory / snapshot.index['papers_path']),
            'papers_sha256': snapshot.descriptor['papers_sha256'],
            'manifest_sha256': snapshot.descriptor['manifest_sha256'],
            'index_sha256': snapshot.descriptor['index_sha256'],
            'response_inventory_sha256':
                snapshot.descriptor['response_inventory_sha256'],
            'config_sha256': snapshot.index.get('config_sha256'),
            'manifest_fingerprint': snapshot.index.get('manifest_fingerprint'),
            'protocol_version': snapshot.index.get('protocol_version'),
            'matching_policy': snapshot.index.get('matching_policy'),
            'content_version': snapshot.index.get('content_version'),
            'policy_fingerprints': snapshot.index.get('policy_fingerprints'),
        },
        'config': {'path': _display(args.config), 'sha256': config_sha},
    }
    abstracts, decisions, catalog_stats = recover_all(
        records, papers_by_id, units, config)
    pending = [_pending_row(record) for record in records
               if not record.get('usable_abstract')]
    status_counts = Counter(decision.get('status') for decision in decisions.values())
    recovery_summary = {
        'pending': len(pending),
        'recovered': len(abstracts),
        'status_counts': dict(sorted(status_counts.items())),
        'recovered_by_dataset': {
            name: sum(1 for record in abstracts.values()
                      if record.get('dataset') == name)
            for name in ('train', 'test')
        },
        'recovered_ids': sorted(abstracts),
        'corpus_path': str(args.corpus),
    }
    audit = build_audit(records, inputs, descriptors, s2, catalog_stats,
                        recovery_summary)
    corpus = build_corpus(pending, abstracts, decisions, inputs,
                          descriptors, s2, catalog_stats)
    protected = (snapshot.directory, *[Path(path) for path in args.cache_root],
                 args.train, args.test_formatted, args.config,
                 *[Path(path) for path in args.s2_cache],
                 args.aboutness, args.reference_cache)
    write_json(args.out, audit, config=config, extra=protected)
    write_json(args.corpus, corpus, config=config, extra=protected)
    print(json.dumps({
        'audit': str(args.out),
        'corpus': str(args.corpus),
        'baseline_usable': audit['coverage']['overall']['usable'],
        'baseline_papers': audit['coverage']['overall']['papers'],
        'pending': len(pending),
        'recovered': corpus['counts']['recovered'],
        'recovered_ids': sorted(corpus['abstracts']),
        'source_units': len(units),
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
