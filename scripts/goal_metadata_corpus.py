"""Build an ordered, label-blind metadata corpus for rated-reference models.

The corpus merges, in fixed priority order:

1. usable originals from the frozen Change 05 snapshot,
2. verified records from the cached goal recovery corpus,
3. accepted public acquisition records discovered at runtime.

It never reads the training ``Label`` column, never talks to the network and
never rewrites source text or source artifacts.  Identity and content
acceptance reuse ``goal_metadata_recovery`` and the accepted-record schema and
checksum helpers in ``goal_metadata_acquire``; there is no second matching
pipeline and no new scoring rule.

Every emitted paper row carries the current six metadata fields, the original
abstract text (or null), its UTF-8 SHA256 and a provenance object.  The corpus
also records before/after coverage by dataset, venue and year, covered/missing
IDs, input checksums, per-source descriptors and the reasons a candidate source
was rejected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from reading_priority.abstract_enrichment.abstracts import (  # noqa: E402
    exact_fingerprint, screen_content, token_count, whitespace_fingerprint)
from reading_priority.abstract_enrichment.config import (  # noqa: E402
    EnrichmentError, load_config)
from reading_priority.abstract_enrichment.io import write_json  # noqa: E402
from reading_priority.abstract_enrichment.matching import (  # noqa: E402
    normalize_doi, normalize_title)
from reading_priority.abstract_enrichment.metadata import paper_fingerprint  # noqa: E402

import goal_metadata_acquire as acquisition  # noqa: E402
import goal_metadata_recovery as recovery  # noqa: E402

import goal_metadata_corroboration as _corroboration  # noqa: E402

SCHEMA_VERSION = 1
KIND = 'reading-priority-metadata-corpus'

# The new tier replays both cached sources; generic confidence rules stay intact.
CORROBORATION_CONFIDENCE = 'confirmed-source-id-corroborated'
CORROBORATION_SCHEMA_VERSION = 1
GENERIC_CONFIDENCE_CLASSES = (
    'confirmed-doi-title-year', 'confirmed-title-year-context',
    'confirmed-title-year-offset')

DEFAULT_SNAPSHOT = ROOT / 'artifacts/change05/main-v5/snapshot'
DEFAULT_TRAIN = ROOT / 'datasets/train.csv'
DEFAULT_TEST = ROOT / 'datasets/test_formatted.csv'
DEFAULT_CONFIG = ROOT / 'experiments/abstracts.json'
DEFAULT_RECOVERED = ROOT / 'artifacts/goal3/metadata-recovered.json'
DEFAULT_ACQUISITION = ROOT / 'artifacts/goal3/metadata-acquisition'
DEFAULT_OUT = ROOT / 'artifacts/goal3/metadata-corpus.json'

IDENTITY_KEYS = ('id', 'title', 'venue', 'year', 'authors', 'doi')


class CorpusError(ValueError):
    """Invalid source input or impossible corpus assembly."""


def _display(path: Path | str) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except (ValueError, OSError):
        return str(path)


def _sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_json(path: Path | str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusError(f'cannot read JSON {path}: {exc}') from exc


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def _normalized_title(value: Any) -> str:
    if not isinstance(value, str):
        return ''
    try:
        return normalize_title(value)
    except (EnrichmentError, TypeError, AttributeError):
        return ''


def _rejection(paper_id: Any, source: str, reason: str, **extra) -> dict:
    row = {'id': paper_id, 'source': source, 'reason': reason}
    row.update({key: value for key, value in extra.items() if value is not None})
    return row


def _identity_reason(record: Any, paper: dict, dataset: str | None,
                     where: str) -> str | None:
    """Compare a stored six-field identity with the current metadata row."""
    if not isinstance(record, dict):
        return f'{where}-not-object'
    for key in IDENTITY_KEYS:
        if record.get(key) != paper.get(key):
            return f'metadata-mismatch:{key}'
    if dataset is not None and 'dataset' in record:
        if record.get('dataset') != dataset:
            return 'metadata-mismatch:dataset'
    return None


def _doi_reason(current: Any, candidate: Any) -> str | None:
    if not candidate:
        return None
    normalized = normalize_doi(current or '')
    if normalized['valid'] and candidate != normalized['normalized']:
        return 'identity-doi-mismatch'
    return None


def _evidence_reason(evidence: Any, allow_offset: bool = False,
                     check_doi: bool = True) -> str | None:
    if not isinstance(evidence, dict):
        return 'identity-evidence-missing'
    if evidence.get('eligible') is not True:
        return 'identity-not-eligible'
    if evidence.get('contradiction') is True:
        return 'identity-contradiction'
    if evidence.get('title_exact') is not True:
        return 'identity-title-not-exact'
    statuses = ('exact', 'offset') if allow_offset else ('exact',)
    if evidence.get('year_status') not in statuses:
        return 'identity-year-not-exact'
    if check_doi and evidence.get('doi_conflict') is True:
        return 'identity-doi-conflict'
    return None


def _candidate_year_reason(candidate: dict, paper: dict,
                           evidence: dict) -> str | None:
    status = evidence.get('year_status')
    candidate_year = candidate.get('year')
    paper_year = paper.get('year')
    if status == 'exact':
        return (None if candidate_year == paper_year
                else 'identity-candidate-year-mismatch')
    if status == 'offset':
        if (isinstance(candidate_year, bool) or not isinstance(candidate_year, int)
                or isinstance(paper_year, bool) or not isinstance(paper_year, int)):
            return 'identity-candidate-year-mismatch'
        delta = candidate_year - paper_year
        if abs(delta) != 1:
            return 'identity-candidate-year-mismatch'
        recorded = evidence.get('year_delta')
        if recorded is not None and recorded != delta:
            return 'identity-candidate-year-mismatch'
        return None
    return 'identity-year-not-exact'


def _candidate_reason(identity: dict, paper: dict) -> str | None:
    candidate = identity.get('candidate')
    if not isinstance(candidate, dict):
        return 'identity-candidate-missing'
    if not candidate.get('work_id'):
        return 'identity-candidate-work-id-missing'
    if _normalized_title(candidate.get('title')) != _normalized_title(
            paper.get('title')):
        return 'identity-candidate-title-mismatch'
    evidence = identity.get('evidence')
    if not isinstance(evidence, dict):
        return 'identity-evidence-missing'
    reason = _candidate_year_reason(candidate, paper, evidence)
    if reason is not None:
        return reason
    return _doi_reason(paper.get('doi'), candidate.get('doi'))


def _corroboration_schema_reason(value: Any) -> str | None:
    """Pre-check the shared corroboration block schema before replaying it."""
    if not isinstance(value, dict):
        return 'identity-corroboration-missing'
    if value.get('schema_version') != CORROBORATION_SCHEMA_VERSION:
        return 'identity-corroboration-schema-unsupported'
    if not isinstance(value.get('s2'), dict):
        return 'identity-corroboration-s2-missing'
    return None


def _corroboration_helper_entry() -> dict:
    """Path and SHA-256 of the strict-tier helper shipped with this compiler."""
    path = Path(_corroboration.__file__).resolve()
    try:
        return {'path': _display(path), 'sha256': _sha256(path)}
    except OSError as exc:
        raise CorpusError(
            f'cannot hash corroboration helper {path}: {exc}') from exc


def _source_files(helper: dict | None = None) -> list[dict]:
    """Every source file whose bytes define this corpus build."""
    files = [{
        'role': 'corpus-compiler',
        'path': _display(Path(__file__)),
        'sha256': _sha256(Path(__file__)),
    }]
    if helper is not None:
        files.append({'role': 'identity-corroboration-helper', **helper})
    return files


def _verify_corroboration(record: dict, paper: dict, acquisition_dir: Path,
                          config: dict) -> tuple[dict | None, str | None]:
    """Replay the strict proof; malformed records become closed rejections."""
    try:
        verified = _corroboration.verify_record(
            record, paper, acquisition_dir, config)
    except _corroboration.CorroborationError as exc:
        detail = str(exc).strip() or 'proof-failed'
        return None, f'identity-corroboration-rejected:{detail}'
    if not isinstance(verified, dict):
        return None, 'identity-corroboration-result-invalid'
    candidate = verified.get('candidate')
    evidence = verified.get('evidence')
    raw = verified.get('raw')
    if (not isinstance(candidate, dict) or not candidate.get('work_id')
            or not isinstance(evidence, dict) or not isinstance(raw, dict)):
        return None, 'identity-corroboration-result-invalid'
    return {'candidate': candidate, 'evidence': evidence, 'raw': raw}, None


def content_reason(title: str, text: Any, sha256: Any, whitespace_sha256: Any,
                   tokens: Any, config: dict) -> str | None:
    """Reuse the accepted text fingerprint and content screens."""
    if not isinstance(text, str) or not text.strip():
        return 'abstract-empty'
    if sha256 != exact_fingerprint(text):
        return 'abstract-checksum-mismatch'
    if (whitespace_sha256 is not None
            and whitespace_sha256 != whitespace_fingerprint(text)):
        return 'whitespace-checksum-mismatch'
    if tokens is not None and tokens != token_count(text):
        return 'token-count-mismatch'
    screened = screen_content(title, text, config)
    if screened.get('content_status') != 'usable':
        return (f'content-gate:{screened.get("content_status")}:'
                f'{screened.get("reason")}')
    return None


def new_text_index() -> dict[str, dict[str, list[tuple[str, str]]]]:
    return {'exact': {}, 'whitespace': {}}


def text_index_conflict(index: dict, normalized_title: str, sha256: Any,
                        whitespace_sha256: Any, paper_id: str) -> dict | None:
    """Reject exact/whitespace text reused under a different normalized title."""
    checks = (
        (index['exact'], sha256,
         'reused-abstract-text-across-different-titles'),
        (index['whitespace'], whitespace_sha256,
         'reused-abstract-whitespace-across-different-titles'),
    )
    for table, key, reason in checks:
        if not key:
            continue
        for other_title, other_id in table.get(key, ()):
            if other_title != normalized_title:
                return {'reason': reason, 'related_ids': [other_id, paper_id]}
    return None


def add_text_index(index: dict, normalized_title: str, sha256: Any,
                   whitespace_sha256: Any, paper_id: str) -> None:
    for name, key in (('exact', sha256), ('whitespace', whitespace_sha256)):
        if key:
            index[name].setdefault(key, []).append((normalized_title, paper_id))


def _snapshot_unit(row: dict, units_by_key: dict) -> tuple[Any, Any, str | None]:
    preferred = []
    fallback = []
    accepted = row.get('accepted_work_id')
    for route in row.get('routes') or ():
        if not isinstance(route, dict) or route.get('status') != 'ok':
            continue
        query_key = route.get('query_key')
        checksum = route.get('unit_sha256')
        if not query_key or not checksum:
            continue
        unit = units_by_key.get(query_key)
        if unit is None or unit.unit.get('checksum') != checksum:
            continue
        body_sha = route.get('body_sha256')
        if body_sha and unit.unit.get('body_sha256') != body_sha:
            continue
        entry = (unit, route)
        if accepted and accepted in (route.get('source_work_ids') or ()):
            preferred.append(entry)
        else:
            fallback.append(entry)
    matches = preferred or fallback
    if not matches:
        return None, None, 'baseline-source-unit-missing'
    return matches[0][0], matches[0][1], None


def _baseline_provenance(row: dict, unit: Any, route: dict,
                         descriptor: dict, file_sha256: str) -> dict:
    query = unit.unit.get('query') or {}
    return {
        'origin': 'baseline-snapshot',
        'source_id': descriptor.get('source_id'),
        'provider': 'openalex',
        'source_url': query.get('url') or descriptor.get('source_url'),
        'license': {
            'license': descriptor.get('license'),
            'rights': descriptor.get('rights'),
        },
        'identity': {
            'match_status': row.get('match_status'),
            'confidence_class': row.get('confidence_class'),
            'matched_work_id': row.get('accepted_work_id'),
            'candidate': {
                'title': row.get('accepted_work_title'),
                'year': row.get('accepted_work_year'),
                'doi': row.get('accepted_work_doi'),
                'source_names': row.get('accepted_source_names'),
            },
            'evidence': row.get('match_evidence'),
            'metadata_fingerprint': row.get('metadata_fingerprint'),
        },
        'content': {
            'content_status': row.get('content_status'),
            'token_count': row.get('abstract_token_count'),
            'whitespace_sha256': row.get('abstract_whitespace_sha256'),
            'raw_abstract_sha256': row.get('raw_abstract_sha256'),
        },
        'raw': {
            'response_path': _display(unit.path),
            'response_file_sha256': file_sha256,
            'response_unit_checksum': unit.unit.get('checksum'),
            'response_body_sha256': unit.unit.get('body_sha256'),
            'query_key': route.get('query_key'),
            'route': route.get('route'),
            'retrieved_utc': route.get('retrieved_utc')
            or unit.unit.get('retrieved_utc'),
            'request_url': query.get('url'),
        },
    }


def validate_baseline(row: dict, paper: dict, paper_obj: Any, dataset: str,
                      units_by_key: dict, descriptor: dict,
                      config: dict) -> tuple[str | None, dict | None, str | None]:
    reason = _identity_reason(row, paper, dataset, 'baseline-row')
    if reason is not None:
        return None, None, reason
    if row.get('metadata_fingerprint') != paper_fingerprint(paper_obj):
        return None, None, 'metadata-fingerprint-mismatch'
    if row.get('usable_abstract') is not True:
        return None, None, 'baseline-not-usable'
    if row.get('content_status') != 'usable':
        return None, None, 'baseline-content-not-usable'
    if row.get('match_status') != 'confirmed':
        return None, None, 'baseline-identity-not-confirmed'
    # The frozen snapshot's confirmed decision is authoritative; a recorded
    # candidate-DOI conflict there is provenance, not a new corpus rejection.
    reason = _evidence_reason(
        row.get('match_evidence'), check_doi=False)
    if reason is not None:
        return None, None, f'baseline-{reason}'
    text = row.get('abstract_text')
    reason = content_reason(
        row.get('title', ''), text, row.get('abstract_sha256'),
        row.get('abstract_whitespace_sha256'),
        row.get('abstract_token_count'), config)
    if reason is not None:
        return None, None, f'baseline-{reason}'
    unit, route, reason = _snapshot_unit(row, units_by_key)
    if reason is not None:
        return None, None, reason
    provenance = _baseline_provenance(
        row, unit, route, descriptor, unit.file_sha256)
    return text, provenance, None


def _cached_license(source: dict) -> dict:
    kind = str(source.get('source_kind') or source.get('source_id') or '')
    license_text = source.get('license') or recovery.OPENALEX_LICENSE
    if 'semantic' in kind.casefold():
        rights = recovery.S2_LICENSE
    else:
        rights = recovery.OPENALEX_RIGHTS
    return {'license': license_text, 'rights': rights}


def validate_cached_record(record: dict, paper: dict, dataset: str,
                           config: dict) -> tuple[str | None, dict | None,
                                                  str | None]:
    reason = _identity_reason(record, paper, dataset, 'cached-record')
    if reason is not None:
        return None, None, reason
    match = record.get('match')
    if not isinstance(match, dict) or match.get('match_status') != 'confirmed':
        return None, None, 'cached-identity-not-confirmed'
    reason = _evidence_reason(match.get('evidence'))
    if reason is not None:
        return None, None, f'cached-{reason}'
    source = record.get('source')
    if not isinstance(source, dict):
        return None, None, 'cached-source-missing'
    work = source.get('work')
    if not isinstance(work, dict):
        return None, None, 'cached-source-work-missing'
    if _normalized_title(work.get('title')) != _normalized_title(
            paper.get('title')):
        return None, None, 'cached-source-title-mismatch'
    if work.get('year') != paper.get('year'):
        return None, None, 'cached-source-year-mismatch'
    if work.get('work_id') != match.get('matched_work_id'):
        return None, None, 'cached-source-work-id-mismatch'
    reason = _doi_reason(paper.get('doi'), work.get('doi'))
    if reason is not None:
        return None, None, f'cached-{reason}'
    text = record.get('abstract_text')
    reason = content_reason(
        paper.get('title', ''), text, record.get('abstract_sha256'),
        record.get('abstract_whitespace_sha256'),
        record.get('abstract_token_count'), config)
    if reason is not None:
        return None, None, f'cached-{reason}'
    relative = source.get('source_path')
    if not isinstance(relative, str) or not relative:
        return None, None, 'cached-source-path-missing'
    path = Path(relative)
    if not path.is_absolute():
        path = ROOT / path
    try:
        path = path.resolve()
    except OSError:
        return None, None, 'cached-source-path-invalid'
    if not path.is_relative_to(ROOT.resolve()):
        return None, None, 'cached-source-outside-repository'
    if not path.is_file():
        return None, None, 'cached-source-missing'
    try:
        file_sha256 = _sha256(path)
    except OSError:
        return None, None, 'cached-source-unreadable'
    if file_sha256 != source.get('source_sha256'):
        return None, None, 'cached-source-checksum-mismatch'
    try:
        unit = _load_json(path)
        recovery._verify_unit(unit, path)
    except (CorpusError, recovery.RecoveryError):
        return None, None, 'cached-source-unit-invalid'
    if unit.get('checksum') != source.get('response_unit_checksum'):
        return None, None, 'cached-response-checksum-mismatch'
    if unit.get('body_sha256') != source.get('response_body_sha256'):
        return None, None, 'cached-response-body-mismatch'
    query_key = source.get('response_query_key')
    if query_key and path.stem != query_key:
        return None, None, 'cached-response-query-key-mismatch'
    provenance = {
        'origin': 'cached-recovery',
        'source_id': source.get('source_id'),
        'provider': 'openalex',
        'source_url': source.get('request_url') or source.get('source_url'),
        'license': _cached_license(source),
        'identity': {
            'match_status': match.get('match_status'),
            'confidence_class': match.get('confidence_class'),
            'matched_work_id': match.get('matched_work_id'),
            'candidate': work,
            'evidence': match.get('evidence'),
        },
        'content': {
            'content_status': 'usable',
            'token_count': record.get('abstract_token_count'),
            'whitespace_sha256': record.get('abstract_whitespace_sha256'),
        },
        'raw': {
            'response_path': _display(path),
            'response_file_sha256': file_sha256,
            'response_unit_checksum': unit.get('checksum'),
            'response_body_sha256': unit.get('body_sha256'),
            'query_key': query_key,
            'route': source.get('request_route'),
            'retrieved_utc': source.get('retrieved_utc'),
            'request_url': source.get('request_url'),
        },
    }
    return text, provenance, None


def load_accepted_records(acquisition_dir: Path | str) -> tuple[
        list[tuple[Path, dict]], list[dict]]:
    """Read every accepted file, preserving per-record rejection reasons."""
    directory = Path(acquisition_dir) / 'accepted'
    records: list[tuple[Path, dict]] = []
    rejections: list[dict] = []
    if not directory.exists():
        return records, rejections
    for path in sorted(directory.glob('*.json')):
        try:
            record = _load_json(path)
        except CorpusError as exc:
            rejections.append(_rejection(
                path.stem, 'acquisition', 'invalid-json',
                path=_display(path), detail=str(exc)))
            continue
        try:
            acquisition._assert_no_label_fields(
                record, f'accepted-record:{path.name}')
        except acquisition.AcquisitionError as exc:
            rejections.append(_rejection(
                path.stem, 'acquisition', 'label-bearing-input',
                path=_display(path), detail=str(exc)))
            continue
        if (not isinstance(record, dict)
                or record.get('schema_version') != acquisition.ACCEPTED_SCHEMA):
            rejections.append(_rejection(
                path.stem, 'acquisition', 'unsupported-accepted-schema',
                path=_display(path)))
            continue
        paper = record.get('paper')
        if (not isinstance(paper, dict)
                or str(paper.get('id')) != path.stem):
            rejections.append(_rejection(
                path.stem, 'acquisition', 'accepted-paper-id-mismatch',
                path=_display(path)))
            continue
        records.append((path, record))
    return records, rejections


def _response_path(acquisition_dir: Path, relative: Any) -> tuple[
        Path | None, str | None]:
    if not isinstance(relative, str) or not relative:
        return None, 'source-response-path-missing'
    parts = Path(relative).parts
    if (len(parts) != 2 or parts[0] != 'responses'
            or Path(parts[1]).name != parts[1]):
        return None, 'source-response-path-invalid'
    path = Path(acquisition_dir) / parts[0] / parts[1]
    if not path.is_file():
        return None, 'source-response-missing'
    return path, None


def _verify_acquisition_unit(record: dict,
                             acquisition_dir: Path) -> tuple[
                                 dict | None, dict | None, str | None]:
    source = record.get('source')
    if not isinstance(source, dict):
        return None, None, 'source-metadata-missing'
    path, reason = _response_path(acquisition_dir, source.get('response_file'))
    if reason is not None:
        return None, None, reason
    try:
        unit = _load_json(path)
    except CorpusError:
        return None, None, 'source-response-invalid-json'
    if not isinstance(unit, dict):
        return None, None, 'source-response-not-object'
    if unit.get('request_id') != path.stem:
        return None, None, 'source-response-request-id-mismatch'
    try:
        checksum = acquisition.unit_checksum(unit)
    except (TypeError, ValueError):
        return None, None, 'source-response-unchecksummed'
    if checksum != source.get('response_checksum'):
        return None, None, 'source-response-checksum-mismatch'
    if unit.get('body_sha256') != source.get('response_body_sha256'):
        return None, None, 'source-response-body-mismatch'
    body = unit.get('body_text')
    if isinstance(body, str) and hashlib.sha256(
            body.encode('utf-8')).hexdigest() != unit.get('body_sha256'):
        return None, None, 'source-response-body-checksum-drift'
    if unit.get('status') != 200:
        return None, None, 'source-response-not-200'
    if unit.get('transport_error'):
        return None, None, 'source-response-transport-error'
    if (source.get('source_id') and unit.get('source')
            and unit.get('source') != source.get('source_id')):
        return None, None, 'source-response-provider-mismatch'
    paper_id = str(record['paper']['id'])
    paper_lookups = [lookup for lookup in (unit.get('lookups') or ())
                     if isinstance(lookup, dict)
                     and lookup.get('paper_id') == paper_id]
    if not paper_lookups:
        return None, None, 'source-response-not-for-paper'
    lookup_kind = source.get('lookup_kind')
    if lookup_kind and not any(
            lookup.get('kind') == lookup_kind for lookup in paper_lookups):
        return None, None, 'source-response-lookup-kind-mismatch'
    try:
        file_sha256 = _sha256(path)
    except OSError:
        return None, None, 'source-response-unreadable'
    raw = {
        'response_path': _display(path),
        'response_file_sha256': file_sha256,
        'response_unit_checksum': unit.get('checksum'),
        'response_body_sha256': unit.get('body_sha256'),
        'request_url': unit.get('url'),
        'retrieved_at': unit.get('retrieved_at'),
        'lookup_kind': source.get('lookup_kind'),
        'lookup_value': source.get('lookup_value'),
        'query_meta': source.get('query_meta'),
    }
    return unit, raw, None


def validate_accepted_record(accepted_path: Path, record: dict, paper: dict,
                             dataset: str, acquisition_dir: Path,
                             config: dict) -> tuple[dict | None, str | None]:
    reason = _identity_reason(
        record.get('paper'), paper, dataset, 'accepted-paper')
    if reason is not None:
        return None, reason
    identity = record.get('identity')
    if not isinstance(identity, dict):
        return None, 'identity-missing'
    if identity.get('match_status') != 'confirmed':
        return None, 'identity-not-confirmed'
    confidence = identity.get('confidence_class')
    corroborated = confidence == CORROBORATION_CONFIDENCE
    if confidence not in GENERIC_CONFIDENCE_CLASSES and not corroborated:
        return None, 'identity-confidence-class-unsupported'
    if corroborated:
        reason = _corroboration_schema_reason(identity.get('corroboration'))
        if reason is not None:
            return None, reason
    reason = _evidence_reason(
        identity.get('evidence'), allow_offset=True)
    if reason is not None:
        return None, reason
    reason = _candidate_reason(identity, paper)
    if reason is not None:
        return None, reason
    abstract = record.get('abstract')
    if not isinstance(abstract, dict):
        return None, 'abstract-missing'
    text = abstract.get('text')
    reason = content_reason(
        paper.get('title', ''), text, abstract.get('sha256'),
        abstract.get('whitespace_sha256'), abstract.get('token_count'), config)
    if reason is not None:
        return None, reason
    _, raw, reason = _verify_acquisition_unit(
        record, acquisition_dir)
    if reason is not None:
        return None, reason
    candidate = identity.get('candidate')
    evidence = identity.get('evidence')
    verified = None
    if corroborated:
        # The helper replays both cached raw responses and enforces canonical
        # candidate/evidence/abstract equality; never trust the declared block.
        verified, reason = _verify_corroboration(
            record, paper, acquisition_dir, config)
        if reason is not None:
            return None, reason
        candidate = verified['candidate']
        evidence = verified['evidence']
    try:
        accepted_sha256 = _sha256(accepted_path)
    except OSError:
        return None, 'accepted-file-unreadable'
    source = record.get('source') or {}
    provenance = {
        'origin': 'accepted-acquisition',
        'source_id': source.get('source_id'),
        'provider': source.get('provider'),
        'source_url': source.get('url'),
        'license': record.get('license'),
        'identity': {
            'match_status': identity.get('match_status'),
            'confidence_class': identity.get('confidence_class'),
            'matched_work_id': (candidate or {}).get('work_id'),
            'candidate': candidate,
            'evidence': evidence,
            'strict_rules': identity.get('strict_rules'),
        },
        'content': {
            'content_status': abstract.get('content_status'),
            'token_count': abstract.get('token_count'),
            'whitespace_sha256': abstract.get('whitespace_sha256'),
            'reconstruction': abstract.get('reconstruction'),
            'source_field': abstract.get('source_field'),
        },
        'raw': {
            'accepted_path': _display(accepted_path),
            'accepted_file_sha256': accepted_sha256,
            **raw,
        },
    }
    if verified is not None:
        provenance['identity']['corroboration'] = identity.get(
            'corroboration')
        provenance['corroboration'] = {
            'schema_version': CORROBORATION_SCHEMA_VERSION,
            'helper': _corroboration_helper_entry(),
            'raw': verified['raw'],
        }
    return provenance, None


def _baseline_status(row: dict) -> dict:
    return {
        'dataset': row.get('dataset'),
        'prior_state': recovery._prior_state(row),
        'match_status': row.get('match_status'),
        'content_status': row.get('content_status'),
        'raw_content_status': row.get('raw_content_status'),
        'match_failure_reason': row.get('match_failure_reason'),
        'content_failure_reason': row.get('content_failure_reason'),
        'quarantine': row.get('quarantine'),
    }


def _cached_status(document: Any) -> dict:
    decisions = document.get('decisions') if isinstance(document, dict) else None
    if not isinstance(decisions, dict):
        return {}
    result = {}
    for paper_id, decision in sorted(decisions.items()):
        if not isinstance(decision, dict):
            continue
        result[paper_id] = {
            'status': decision.get('status'),
            'reason': decision.get('reason'),
            'prior_state': decision.get('prior_state'),
            'match_status': decision.get('match_status'),
            'failure_reason': decision.get('failure_reason'),
        }
    return result


def _coverage(metadata: list[dict], covered: set[str]) -> dict:
    records = [{
        'id': row['id'],
        'dataset': row['dataset'],
        'venue': row['venue'],
        'year': row['year'],
        'usable_abstract': row['id'] in covered,
    } for row in metadata]
    cells = recovery.baseline_coverage(records)
    return {
        'overall': cells['overall'],
        'by_dataset': cells['by_dataset'],
        'by_venue': cells['by_venue'],
        'by_year': cells['by_year'],
        'covered_ids': [row['id'] for row in metadata
                        if row['id'] in covered],
        'missing_ids': [row['id'] for row in metadata
                        if row['id'] not in covered],
    }


def _input_entry(inputs: dict, path: Path, role: str,
                 sha256: str | None = None) -> None:
    key = str(path.resolve())
    entry = inputs.get(key)
    if entry is None:
        entry = {
            'path': _display(path),
            'sha256': sha256 or _sha256(path),
            'role': role,
            'roles': [role],
        }
        inputs[key] = entry
        return
    if sha256 is not None and entry['sha256'] != sha256:
        raise CorpusError(f'input checksum drift for {path}')
    if role not in entry['roles']:
        entry['roles'].append(role)


def _acquisition_descriptor(directory: Path, accepted_paths: list[Path],
                            response_paths: list[Path]) -> dict:
    return {
        'source_id': f'accepted-acquisition:{_display(directory)}',
        'kind': 'accepted-public-acquisition',
        'path': _display(directory),
        'accepted_directory': _display(directory / 'accepted'),
        'responses_directory': _display(directory / 'responses'),
        'accepted_files': {path.name: _sha256(path)
                           for path in accepted_paths},
        'response_files': {path.name: _sha256(path)
                           for path in response_paths},
        'accepted_records': len(accepted_paths),
        'response_units': len(response_paths),
        'license_note': (
            'Provider license and abstract-rights notes are copied per row; '
            'this corpus does not assert that all abstract text is CC0.'),
    }


def _cached_descriptor(path: Path, document: Any) -> dict:
    counts = document.get('counts') if isinstance(document, dict) else None
    return {
        'source_id': f'cached-recovery:{_display(path)}',
        'kind': 'recovered-abstract-cache',
        'path': _display(path),
        'sha256': _sha256(path),
        'schema_version': (document.get('schema_version')
                           if isinstance(document, dict) else None),
        'cached_kind': (document.get('kind')
                        if isinstance(document, dict) else None),
        'counts': counts if isinstance(counts, dict) else None,
        'notes': [
            'Only records whose current six-field identity, text checksum and '
            'response unit verify are used; cached text is never rewritten.'],
    }


def build_corpus(args: argparse.Namespace, argv: list[str]) -> dict:
    try:
        config, config_sha256 = load_config(args.config)
    except EnrichmentError as exc:
        raise CorpusError(str(exc)) from exc
    train = recovery.load_metadata_papers(args.train, training=True)
    test = recovery.load_metadata_papers(args.test_formatted, training=False)
    if len(train) != 2494 or len(test) != 596:
        raise CorpusError(
            f'unexpected dataset counts train={len(train)} test={len(test)}')
    if {paper.id for paper in train} & {paper.id for paper in test}:
        raise CorpusError('train/test IDs overlap')
    ordered = ([(paper, 'train') for paper in train]
               + [(paper, 'test') for paper in test])
    if len(ordered) != 3090:
        raise CorpusError(f'expected 3,090 current papers, got {len(ordered)}')
    if len({paper.id for paper, _ in ordered}) != len(ordered):
        raise CorpusError('current metadata contains duplicate IDs')
    metadata = [{
        'id': paper.id,
        'title': paper.title,
        'venue': paper.venue,
        'year': paper.year,
        'authors': paper.authors,
        'doi': paper.doi,
        'dataset': dataset,
    } for paper, dataset in ordered]
    by_id = {row['id']: row for row in metadata}

    snapshot = recovery.read_snapshot_source(args.snapshot)
    if len(snapshot.records) != 3090:
        raise CorpusError(
            f'expected 3,090 baseline records, got {len(snapshot.records)}')
    baseline_by_id = {record['id']: record for record in snapshot.records}
    if len(baseline_by_id) != len(snapshot.records):
        raise CorpusError('baseline snapshot contains duplicate IDs')
    if set(baseline_by_id) != set(by_id):
        missing = sorted(set(by_id) - set(baseline_by_id))[:5]
        extra = sorted(set(baseline_by_id) - set(by_id))[:5]
        raise CorpusError(
            f'baseline/current ID mismatch missing={missing} extra={extra}')
    manifest_checksums = snapshot.manifest.get('dataset_checksums', {})
    expected_train = manifest_checksums.get('train_csv')
    expected_test = manifest_checksums.get('test_formatted')
    actual_train = _sha256(args.train)
    actual_test = _sha256(args.test_formatted)
    if expected_train is not None and expected_train != actual_train:
        raise CorpusError('train dataset checksum differs from snapshot manifest')
    if expected_test is not None and expected_test != actual_test:
        raise CorpusError('test dataset checksum differs from snapshot manifest')
    if snapshot.index.get('config_sha256') not in (None, config_sha256):
        raise CorpusError(
            'current abstract-enrichment config differs from the frozen snapshot')
    units_by_key = {unit.query_key: unit for unit in snapshot.units}
    if len(units_by_key) != len(snapshot.units):
        raise CorpusError('snapshot contains duplicate response query keys')

    inputs: dict[str, dict] = {}
    _input_entry(inputs, args.train, 'dataset:train', actual_train)
    _input_entry(inputs, args.test_formatted, 'dataset:test', actual_test)
    _input_entry(inputs, args.config, 'abstract-enrichment-config', config_sha256)
    for name, sha256 in sorted(snapshot.descriptor.get('files', {}).items()):
        _input_entry(inputs, snapshot.directory / name,
                     f'baseline-snapshot:{name}', sha256)

    abstracts: dict[str, dict] = {}
    rejections: list[dict] = []
    text_index = new_text_index()

    def accept(paper_id: str, text: str, provenance: dict) -> None:
        abstracts[paper_id] = {
            'text': text,
            'sha256': exact_fingerprint(text),
            'whitespace_sha256': whitespace_fingerprint(text),
            'provenance': provenance,
        }
        add_text_index(
            text_index, _normalized_title(by_id[paper_id]['title']),
            exact_fingerprint(text), whitespace_fingerprint(text), paper_id)

    # 1. Frozen baseline usable originals.
    baseline_covered: set[str] = set()
    for paper, dataset in ordered:
        row = baseline_by_id[paper.id]
        if row.get('usable_abstract') is not True:
            # Source-missing reasons are preserved in source_status; they are
            # not candidate rejections by the corpus merge.
            continue
        text, provenance, reason = validate_baseline(
            row, by_id[paper.id], paper, dataset, units_by_key,
            snapshot.descriptor, config)
        if reason is not None:
            rejections.append(_rejection(
                paper.id, 'baseline', reason,
                response=_display(snapshot.directory)))
            continue
        accept(paper.id, text, provenance)
        baseline_covered.add(paper.id)
        raw = provenance.get('raw') or {}
        if raw.get('response_path'):
            _input_entry(inputs, ROOT / raw['response_path'],
                         'baseline-response',
                         raw.get('response_file_sha256'))
    before_coverage = _coverage(metadata, baseline_covered)

    # 2. Verified cached recovery records.
    cached_added: list[str] = []
    if not Path(args.recovered).is_file():
        raise CorpusError(f'missing cached recovery corpus: {args.recovered}')
    cached_document = _load_json(args.recovered)
    _input_entry(inputs, args.recovered, 'cached-recovery')
    cached_abstracts = (cached_document.get('abstracts')
                        if isinstance(cached_document, dict) else None)
    if not isinstance(cached_abstracts, dict):
        raise CorpusError('cached recovery corpus has no abstracts object')
    for paper_id, record in sorted(cached_abstracts.items()):
        paper = by_id.get(str(paper_id))
        if paper is None:
            rejections.append(_rejection(
                paper_id, 'cached-recovery', 'stale-identity:unknown-id',
                path=_display(args.recovered)))
            continue
        if paper_id in abstracts:
            rejections.append(_rejection(
                paper_id, 'cached-recovery',
                'covered-by-higher-priority-source',
                path=_display(args.recovered)))
            continue
        if not isinstance(record, dict):
            rejections.append(_rejection(
                paper_id, 'cached-recovery', 'record-not-object',
                path=_display(args.recovered)))
            continue
        text, provenance, reason = validate_cached_record(
            record, paper, paper['dataset'], config)
        if reason is not None:
            rejections.append(_rejection(
                paper_id, 'cached-recovery', reason,
                path=_display(args.recovered)))
            continue
        normalized = _normalized_title(paper['title'])
        conflict = text_index_conflict(
            text_index, normalized, exact_fingerprint(text),
            whitespace_fingerprint(text), paper_id)
        if conflict is not None:
            rejections.append(_rejection(
                paper_id, 'cached-recovery', conflict['reason'],
                path=_display(args.recovered),
                related_ids=conflict['related_ids']))
            continue
        accept(paper_id, text, provenance)
        cached_added.append(paper_id)
        source_path = (provenance.get('raw') or {}).get('response_path')
        if source_path:
            _input_entry(inputs, ROOT / source_path,
                         'cached-recovery-response')
    cached_descriptor = _cached_descriptor(Path(args.recovered), cached_document)

    # 3. Dynamically discovered accepted acquisition records.
    acquisition_dirs = ([Path(path) for path in args.acquisition]
                        if args.acquisition else [DEFAULT_ACQUISITION])
    acquisition_sources = []
    acquisition_added: list[str] = []
    accepted_discovered = 0
    for directory in acquisition_dirs:
        records, load_rejections = load_accepted_records(directory)
        accepted_discovered += len(records) + len(load_rejections)
        rejections.extend(load_rejections)
        accepted_paths = sorted((directory / 'accepted').glob('*.json'))
        response_dir = directory / 'responses'
        response_paths = sorted(response_dir.glob('*.json'))
        for path in accepted_paths:
            _input_entry(inputs, path, 'acquisition-accepted')
        for path in response_paths:
            _input_entry(inputs, path, 'acquisition-response')
        for path, record in records:
            paper_id = str(record['paper']['id'])
            paper = by_id.get(paper_id)
            if paper is None:
                rejections.append(_rejection(
                    paper_id, 'acquisition', 'stale-identity:unknown-id',
                    path=_display(path)))
                continue
            if paper_id in abstracts:
                rejections.append(_rejection(
                    paper_id, 'acquisition',
                    'covered-by-higher-priority-source',
                    path=_display(path)))
                continue
            provenance, reason = validate_accepted_record(
                path, record, paper, paper['dataset'], directory, config)
            if reason is not None:
                rejections.append(_rejection(
                    paper_id, 'acquisition', reason,
                    path=_display(path)))
                continue
            abstract = record['abstract']
            normalized = _normalized_title(paper['title'])
            conflict = text_index_conflict(
                text_index, normalized, abstract.get('sha256'),
                abstract.get('whitespace_sha256'), paper_id)
            if conflict is not None:
                rejections.append(_rejection(
                    paper_id, 'acquisition', conflict['reason'],
                    path=_display(path),
                    related_ids=conflict['related_ids']))
                continue
            accept(paper_id, abstract['text'], provenance)
            acquisition_added.append(paper_id)
        acquisition_sources.append(_acquisition_descriptor(
            directory, accepted_paths, response_paths))

    papers = []
    for row in metadata:
        abstract = abstracts.get(row['id'])
        papers.append({
            'id': row['id'],
            'title': row['title'],
            'venue': row['venue'],
            'year': row['year'],
            'authors': row['authors'],
            'doi': row['doi'],
            'dataset': row['dataset'],
            'abstract': abstract['text'] if abstract else None,
            'abstract_sha256': abstract['sha256'] if abstract else None,
            'abstract_provenance': (
                abstract['provenance'] if abstract else None),
        })
    if len(papers) != 3090:
        raise CorpusError(f'corpus must contain 3,090 rows, got {len(papers)}')
    if len({paper['id'] for paper in papers}) != len(papers):
        raise CorpusError('corpus contains duplicate IDs')
    if [paper['id'] for paper in papers] != [row['id'] for row in metadata]:
        raise CorpusError('corpus order differs from current metadata order')
    for paper in papers:
        if (paper['abstract'] is None) != (
                paper['abstract_sha256'] is None):
            raise CorpusError(f'abstract/hash mismatch for {paper["id"]}')
        if (paper['abstract'] is None) != (
                paper['abstract_provenance'] is None):
            raise CorpusError(f'abstract/provenance mismatch for {paper["id"]}')
        if paper['abstract'] is not None:
            if not paper['abstract']:
                raise CorpusError(f'empty abstract for {paper["id"]}')
            if paper['abstract_sha256'] != exact_fingerprint(
                    paper['abstract']):
                raise CorpusError(
                    f'abstract checksum mismatch for {paper["id"]}')

    covered = set(abstracts)
    after_coverage = _coverage(metadata, covered)
    source_status = {
        'baseline_missing': {
            record['id']: _baseline_status(record)
            for record in snapshot.records
            if not record.get('usable_abstract')
        },
        'cached_recovery': _cached_status(cached_document),
    }
    rejections.sort(key=lambda item: (
        str(item.get('source')), str(item.get('id')),
        str(item.get('reason')), str(item.get('path') or '')))
    sources = [snapshot.descriptor]
    if cached_descriptor is not None:
        sources.append(cached_descriptor)
    sources.extend(acquisition_sources)
    helper_entry = _corroboration_helper_entry()
    provenance = {
        'schema_version': SCHEMA_VERSION,
        'tool': 'scripts/goal_metadata_corpus.py',
        'command': {
            'argv': ['python', 'scripts/goal_metadata_corpus.py', *argv],
            'cwd': _display(ROOT),
        },
        'source_code_sha256': _sha256(Path(__file__)),
        'source_files': _source_files(helper_entry),
        'inputs': sorted(inputs.values(), key=lambda item: item['path']),
        'sources': sources,
        'versions': {
            'corpus_schema_version': SCHEMA_VERSION,
            'acquisition_version': acquisition.ACQUISITION_VERSION,
            'acquisition_unit_schema': acquisition.UNIT_SCHEMA,
            'accepted_record_schema': acquisition.ACCEPTED_SCHEMA,
            'identity_corroboration': {
                'confidence_class': CORROBORATION_CONFIDENCE,
                'schema_version': CORROBORATION_SCHEMA_VERSION,
                'helper_available': _corroboration is not None,
                'helper_sha256': (helper_entry or {}).get('sha256'),
            },
            'abstract_config': {
                'sha256': config_sha256,
                'protocol_version': config.get('protocol_version'),
                'match_policy': (config.get('matching') or {}).get('policy'),
                'content_version': (config.get('content') or {}).get(
                    'reconstructor'),
            },
            'baseline_snapshot': {
                'protocol_version': snapshot.index.get('protocol_version'),
                'matching_policy': snapshot.index.get('matching_policy'),
                'content_version': snapshot.index.get('content_version'),
                'config_sha256': snapshot.index.get('config_sha256'),
                'manifest_fingerprint': snapshot.index.get(
                    'manifest_fingerprint'),
                'response_inventory_sha256': snapshot.index.get(
                    'response_inventory_sha256'),
            },
        },
        'policy': {
            'network': 'none',
            'source_text_mutation': 'none',
            'source_order': (
                'baseline usable originals, then cached recovery, then accepted '
                'public acquisitions; higher-priority text is never overwritten'),
            'acceptance': (
                'existing abstract-match-v1 identity evidence and '
                'screen_content gates are required; current six-field metadata '
                'is compared with the dataset rows; the strict '
                'confirmed-source-id-corroborated class additionally replays '
                'both cached raw responses through goal_metadata_corroboration '
                'and fails closed on any proof mismatch'),
            'reuse_guard': (
                'exact and whitespace text hashes are rejected when already '
                'present under a different normalized title'),
            'scope': 'all 3,090 current train/test metadata rows in dataset order',
        },
        'rights': {
            'note': (
                'Licensing and abstract-redistribution notes are recorded per '
                'abstract from its provider; no blanket CC0 claim is made for '
                'all abstract text.'),
            'openalex': {
                'license': recovery.OPENALEX_LICENSE,
                'rights': recovery.OPENALEX_RIGHTS,
            },
            'semantic_scholar': {
                'license': recovery.S2_LICENSE,
            },
        },
        'counts': {
            'papers': len(papers),
            'baseline_usable': len(baseline_covered),
            'cached_recovery_added': len(cached_added),
            'acquired_added': len(acquisition_added),
            'covered': len(covered),
            'missing': len(papers) - len(covered),
            'accepted_records_discovered': accepted_discovered,
            'rejections': len(rejections),
        },
        'limitations': [
            'Coverage is nonrandom across venues and years; improved coverage '
            'alone is not model-performance evidence.',
            'Accepted records are discovered at runtime, so counts reflect the '
            'current acquisition directories rather than an earlier snapshot.',
            'Only public source text is used; no generated summary, provider '
            'TLDR, model output or training-target value is present.',
            'Frozen baseline rows retain the snapshot confirmed decision; any '
            'candidate-DOI conflict recorded there is provenance, not a new '
            'corpus rejection.',
            'Redistribution rights for abstract text remain provider-specific '
            'and are not resolved by this corpus.',
        ],
    }
    document = {
        'schema_version': SCHEMA_VERSION,
        'kind': KIND,
        'created_utc': _now(),
        'papers': papers,
        'provenance': provenance,
        'coverage': {
            'before': before_coverage,
            'after': after_coverage,
            'covered_ids': after_coverage['covered_ids'],
            'missing_ids': after_coverage['missing_ids'],
        },
        'rejections': rejections,
        'source_status': source_status,
    }
    try:
        acquisition._assert_no_label_fields(document, 'metadata-corpus')
    except acquisition.AcquisitionError as exc:
        raise CorpusError(str(exc)) from exc
    return document


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT,
                        help='metadata corpus JSON output')
    parser.add_argument('--snapshot', type=Path, default=DEFAULT_SNAPSHOT,
                        help='frozen Change 05 snapshot directory or index.json')
    parser.add_argument('--train', type=Path, default=DEFAULT_TRAIN)
    parser.add_argument('--test-formatted', type=Path, default=DEFAULT_TEST)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--recovered', type=Path, default=DEFAULT_RECOVERED,
                        help='cached goal recovery corpus (verified, read-only)')
    parser.add_argument('--acquisition', type=Path, action='append',
                        default=None,
                        help='accepted/acquisition directory; repeatable; '
                             'defaults to artifacts/goal3/metadata-acquisition')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)
    document = build_corpus(args, raw_argv)
    config, _ = load_config(args.config)
    protected = (args.snapshot, args.train, args.test_formatted, args.config,
                 args.recovered, *[Path(path) for path in (
                     args.acquisition or [DEFAULT_ACQUISITION])])
    write_json(args.out, document, config=config, extra=protected)
    counts = document['provenance']['counts']
    print(json.dumps({
        'out': _display(args.out),
        'papers': counts['papers'],
        'baseline_usable': counts['baseline_usable'],
        'cached_recovery_added': counts['cached_recovery_added'],
        'acquired_added': counts['acquired_added'],
        'covered': counts['covered'],
        'missing': counts['missing'],
        'rejections': counts['rejections'],
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
