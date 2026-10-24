"""Read the frozen main-v5 sidecars without refreshing or changing them."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from ..classical import load_context
from ..splits import fingerprint
from .config import PilotError, check_reference, reference_path


@dataclass(frozen=True)
class PilotPaper:
    id: str
    title: str
    venue: str
    year: int
    text: str
    text_sha256: str
    usable_abstract: bool
    abstract_text: str | None
    abstract_token_count: int
    metadata_fingerprint: str


@dataclass(frozen=True)
class DevelopmentTextPool:
    ids: tuple[str, ...]
    papers: tuple[PilotPaper, ...]
    text_fingerprints: tuple[tuple[str, str], ...]
    metadata_fingerprints: tuple[tuple[str, str], ...]
    usable_ids: frozenset[str]
    fallback_ids: frozenset[str]
    feature_input_identity: str
    snapshot_provenance_identity: str
    snapshot_index_sha256: str
    snapshot_papers_sha256: str

    def __post_init__(self):
        if self.ids != tuple(sorted(self.ids)):
            raise PilotError('development text pool must use canonical string-ID order')
        if len(self.ids) != len(set(self.ids)) or len(self.ids) != 2196:
            raise PilotError('development text pool must contain exactly 2,196 unique IDs')
        if tuple(item.id for item in self.papers) != self.ids:
            raise PilotError('pilot paper order differs from pool IDs')
        if tuple(self.text_fingerprints) != tuple(
                (paper.id, paper.text_sha256) for paper in self.papers):
            raise PilotError('text fingerprints differ from pool papers')
        if self.usable_ids | self.fallback_ids != frozenset(self.ids):
            raise PilotError('usable/fallback partition is incomplete')
        if self.usable_ids & self.fallback_ids:
            raise PilotError('usable/fallback partition overlaps')

    def by_id(self):
        return {paper.id: paper for paper in self.papers}


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise PilotError(f'cannot read frozen snapshot JSON {path}: {exc}') from exc


def _read_sidecars(path):
    records = {}
    try:
        lines = Path(path).read_text(encoding='utf-8').splitlines()
    except OSError as exc:
        raise PilotError(f'cannot read frozen paper sidecars {path}: {exc}') from exc
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PilotError(f'invalid frozen sidecar JSON: {exc}') from exc
        identity = record.get('id')
        if not isinstance(identity, str) or not identity:
            raise PilotError('frozen sidecar lacks a nonempty string ID')
        if identity in records:
            raise PilotError(f'duplicate frozen sidecar ID: {identity}')
        records[identity] = record
    return records


def validate_snapshot(config):
    paths = {name: check_reference(config['references'][name], name)
             for name in ('snapshot_index', 'snapshot_manifest', 'snapshot_papers')}
    index = _read_json(paths['snapshot_index'])
    manifest = _read_json(paths['snapshot_manifest'])
    if index.get('feature_input_identity') != config['expected_identities']['feature_input_identity']:
        raise PilotError('snapshot feature-input identity differs from the authorized pilot')
    if index.get('snapshot_provenance_identity') != config['expected_identities']['snapshot_provenance_identity']:
        raise PilotError('snapshot provenance identity differs from the authorized pilot')
    if index.get('counts', {}).get('papers') != 3090:
        raise PilotError('snapshot does not contain exactly 3,090 papers')
    if index.get('counts', {}).get('usable_abstracts') != 1451:
        raise PilotError('snapshot usable-abstract count differs')
    if index.get('fallback_serializer') != config['enriched_text']['serializer']:
        raise PilotError('snapshot fallback serializer differs')
    if manifest.get('labels_included') is not False:
        raise PilotError('snapshot manifest must remain label-free')
    if manifest.get('metadata_fingerprint') != index.get('manifest_fingerprint'):
        raise PilotError('snapshot manifest/index metadata fingerprint differs')
    return {
        'index': index, 'manifest': manifest,
        'paths': paths,
    }


def _check_text(record, title, config):
    serializer = config['enriched_text']['serializer']
    if record.get('fallback_serializer') != serializer:
        raise PilotError(f'paper {record["id"]}: fallback serializer differs')
    usable = record.get('usable_abstract')
    if type(usable) is not bool:
        raise PilotError(f'paper {record["id"]}: usable flag must be boolean')
    text = record.get('fallback_text')
    if not isinstance(text, str) or not text.strip():
        raise PilotError(f'paper {record["id"]}: empty fallback text')
    abstract = record.get('abstract_text')
    if usable:
        if not isinstance(abstract, str) or not abstract.strip():
            raise PilotError(f'paper {record["id"]}: usable abstract is missing')
        expected = title + '\n\n' + abstract
    else:
        if abstract is not None:
            raise PilotError(f'paper {record["id"]}: fallback record carries an abstract')
        expected = title
    if text != expected:
        raise PilotError(f'paper {record["id"]}: fallback text differs from serializer')
    if text != record.get('fallback_text'):
        raise PilotError(f'paper {record["id"]}: unstable fallback text')
    return text, usable, abstract


def build_development_pool(config, context=None, snapshot=None):
    if context is None:
        context = load_context(reference_path(config['references']['classical_config']))
    if snapshot is None:
        snapshot = validate_snapshot(config)
    index = snapshot['index']
    manifest = snapshot['manifest']
    sidecars = _read_sidecars(snapshot['paths']['snapshot_papers'])
    if len(sidecars) != 3090:
        raise PilotError('frozen sidecar count differs from 3,090')
    if sorted(sidecars) != manifest.get('ordered_ids'):
        raise PilotError('frozen sidecar IDs differ from the manifest order')
    records = {paper.id: paper for paper in context.papers}
    if len(records) != len(context.papers):
        raise PilotError('duplicate source metadata IDs')
    if set(sidecars) != set(records) | set(
            record['id'] for record in manifest['papers'] if record['dataset'] == 'test'):
        raise PilotError('frozen snapshot papers are not the exact train/test complement')
    if len(context.reserved) != 298:
        raise PilotError('reserved final set is not 298 papers')
    development_ids = sorted(paper.id for paper in context.papers
                             if paper.id not in context.reserved)
    if len(development_ids) != 2196:
        raise PilotError('development set is not 2,196 papers')
    sidecar_by_id = sidecars
    manifest_by_id = {record['id']: record for record in manifest['papers']}
    papers, usable_ids, fallback_ids = [], set(), set()
    for identity in development_ids:
        source = records[identity]
        manifest_record = manifest_by_id.get(identity)
        sidecar = sidecar_by_id.get(identity)
        if manifest_record is None or sidecar is None:
            raise PilotError(f'development paper missing from snapshot: {identity}')
        if sidecar.get('dataset') != 'train' or manifest_record.get('dataset') != 'train':
            raise PilotError(f'development paper is not marked train: {identity}')
        if sidecar.get('title') != source.title or manifest_record.get('title') != source.title:
            raise PilotError(f'frozen title differs from source title: {identity}')
        if sidecar.get('venue') != source.venue or sidecar.get('year') != source.year:
            raise PilotError(f'frozen metadata differs from source metadata: {identity}')
        expected_metadata = fingerprint({
            'id': source.id, 'title': source.title, 'venue': source.venue,
            'year': source.year, 'authors': source.authors, 'doi': source.doi})
        if (sidecar.get('metadata_fingerprint') != expected_metadata
                or manifest_record.get('metadata_fingerprint') != expected_metadata):
            raise PilotError(f'frozen metadata fingerprint differs: {identity}')
        text, usable, abstract = _check_text(sidecar, source.title, config)
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        if usable:
            usable_ids.add(identity)
        else:
            fallback_ids.add(identity)
        papers.append(PilotPaper(
            id=identity, title=source.title, venue=source.venue, year=source.year,
            text=text, text_sha256=digest, usable_abstract=usable,
            abstract_text=abstract,
            abstract_token_count=int(sidecar.get('abstract_token_count', 0)),
            metadata_fingerprint=expected_metadata))
    if len(usable_ids) != 1028:
        raise PilotError(f'development usable-abstract count {len(usable_ids)} != 1,028')
    if sidecars and index.get('feature_input_identity') != config['expected_identities']['feature_input_identity']:
        raise PilotError('snapshot feature identity changed after loading sidecars')
    return DevelopmentTextPool(
        ids=tuple(paper.id for paper in papers), papers=tuple(papers),
        text_fingerprints=tuple((paper.id, paper.text_sha256) for paper in papers),
        metadata_fingerprints=tuple((paper.id, paper.metadata_fingerprint)
                                    for paper in papers),
        usable_ids=frozenset(usable_ids), fallback_ids=frozenset(fallback_ids),
        feature_input_identity=index['feature_input_identity'],
        snapshot_provenance_identity=index['snapshot_provenance_identity'],
        snapshot_index_sha256=config['references']['snapshot_index']['sha256'],
        snapshot_papers_sha256=config['references']['snapshot_papers']['sha256'])


def venue_counts(pool, venues):
    grouped = {venue: {'n': 0, 'usable': 0, 'fallback': 0}
               for venue in venues}
    for paper in pool.papers:
        if paper.venue not in grouped:
            grouped[paper.venue] = {'n': 0, 'usable': 0, 'fallback': 0}
        entry = grouped[paper.venue]
        entry['n'] += 1
        entry['usable' if paper.usable_abstract else 'fallback'] += 1
    return grouped
