"""Guard development metadata and truth before inference or analytical lookup."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

from ..semantic import development_records
from ..splits import fingerprint, normalize_title
from .config import RepresentationError


@dataclass(frozen=True)
class DevelopmentScope:
    titles: tuple
    reserved_ids: frozenset
    reserved_groups: frozenset

    @classmethod
    def from_context(cls, context):
        records = {p.id: p for p in context.papers}
        reserved_groups = frozenset(normalize_title(records[i].title) for i in context.reserved)
        ids = tuple(sorted(set(records) - context.reserved))
        papers = development_records(context, ids)
        if len(papers) != 2196:
            raise RepresentationError('development requires exactly 2,196 eligible papers')
        return cls(tuple((p.id, p.title) for p in papers),
                   frozenset(context.reserved), reserved_groups)

    @property
    def identity(self):
        return fingerprint({'phase': 'development', 'titles': self.titles,
                            'reserved_ids': sorted(self.reserved_ids),
                            'reserved_groups': sorted(self.reserved_groups)})

    def validate_rows(self, rows, *, phase='development'):
        if phase != 'development':
            raise RepresentationError('development scope cannot admit another phase')
        lookup = dict(self.titles)
        ids = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {'id', 'title', 'input_sha256'}:
                raise RepresentationError('worker rows admit only id/title/input digest, no labels or metadata')
            identity, title = row['id'], row['title']
            if (identity in self.reserved_ids or not isinstance(title, str)
                    or normalize_title(title) in self.reserved_groups):
                raise RepresentationError('protected ID/title group in development request')
            if identity not in lookup or lookup[identity] != title:
                raise RepresentationError('test/unknown ID or changed development title')
            if row['input_sha256'] != hashlib.sha256(title.encode('utf-8')).hexdigest():
                raise RepresentationError('input/title fingerprint drift')
            ids.append(identity)
        if not ids or len(set(ids)) != len(ids):
            raise RepresentationError('worker rows require unique nonempty IDs')
        return tuple(ids)

    def rows(self, ids):
        lookup = dict(self.titles)
        ids = tuple(ids)
        if not ids or any(i not in lookup for i in ids):
            raise RepresentationError('protected/test/unknown metadata requested')
        rows = [{'id': i, 'title': lookup[i],
                 'input_sha256': hashlib.sha256(lookup[i].encode('utf-8')).hexdigest()}
                for i in ids]
        self.validate_rows(rows)
        return rows

    def labels_for(self, ids, guard):
        # Validate the entire request before the first value lookup.
        ids = tuple(ids)
        self.rows(ids)
        return guard.labels_for(ids)
