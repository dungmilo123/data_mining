"""Strict CSV contracts; metadata never carries labels.

Column order is arbitrary, column sets and row widths are exact. IDs retain
literal text, including leading zeros. Years/labels use integer tokens, not
floating-point coercion. Only blank authors are normalized. DOI is diagnostic,
never identity. All reads are UTF-8 strict and leave sources unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

COLUMNS = ('id', 'title', 'venue', 'year', 'authors', 'doi')
ROOT = Path(__file__).resolve().parents[2]
INPUTS = {name: ROOT / 'datasets' / name for name in
          ('train.csv', 'Test.csv', 'test_formatted.csv', 'Submission.csv')}


@dataclass(frozen=True)
class Paper:
    id: str
    title: str
    venue: str
    year: int
    authors: str
    doi: str


@dataclass(frozen=True)
class Dataset:
    papers: tuple[Paper, ...]
    labels: dict[str, int] | None


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(text, columns, source='<text>'):
    """Validate raw shape before mapping cells, retaining empty strings."""
    try:
        reader = csv.reader(io.StringIO(text, newline=''), strict=True)
        header = next(reader, None)
        if header is None or len(header) != len(set(header)) or set(header) != set(columns):
            raise ValueError(f'{source}: invalid header {header}; expected {list(columns)}')
        records = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f'{source}: record ending line {reader.line_num}: '
                                 f'row width {len(row)}, expected {len(header)}')
            records.append(dict(zip(header, row)))
        return records
    except csv.Error as exc:
        raise ValueError(f'{source}: malformed CSV: {exc}') from exc


def integer(token, field, source):
    if not re.fullmatch(r'[+-]?[0-9]+', token):
        raise ValueError(f'{source}: {field}: expected integer token, got {token!r}')
    return int(token)


def unique_ids(records, source):
    ids = [r['id'] for r in records]
    if any(not isinstance(x, str) or not x.strip() for x in ids):
        raise ValueError(f'{source}: id must be a nonempty string')
    duplicates = sorted(k for k, n in Counter(ids).items() if n > 1)
    if duplicates:
        raise ValueError(f'{source}: duplicate ids: {duplicates[:10]}')
    return set(ids)


def parse_papers(text, training=False, source='<text>'):
    records = read_rows(text, (*COLUMNS, 'Label') if training else COLUMNS, source)
    unique_ids(records, source)
    papers, labels = [], {} if training else None
    for n, r in enumerate(records, 2):
        where = f'{source}: record {n} id={r["id"]!r}'
        for field in ('title', 'venue'):
            if not r[field].strip():
                raise ValueError(f'{where}: empty {field}')
        year = integer(r['year'], 'year', where)
        authors = r['authors'] if r['authors'].strip() else ''
        papers.append(Paper(r['id'], r['title'], r['venue'], year, authors, r['doi']))
        if training:
            label = integer(r['Label'], 'Label', where)
            if label not in range(1, 6):
                raise ValueError(f'{where}: Label outside [1,5]')
            labels[r['id']] = label
    return Dataset(tuple(papers), labels)


def load_papers(path, training=False):
    return parse_papers(Path(path).read_text(encoding='utf-8'), training, str(path))


def load_template(path):
    rows = read_rows(Path(path).read_text(encoding='utf-8'), ('id', 'priority'), str(path))
    unique_ids(rows, str(path))
    for r in rows:
        try:
            priority = float(r['priority'])
        except ValueError as exc:
            raise ValueError(f'{path}: id={r["id"]}: invalid priority') from exc
        if not math.isfinite(priority) or priority < 0:
            raise ValueError(f'{path}: id={r["id"]}: priority must be finite and nonnegative')
    return rows


def check_identities(train, test, template, expected_rows=596):
    train_ids = unique_ids([asdict(p) for p in train.papers], 'train')
    test_ids = unique_ids([asdict(p) for p in test.papers], 'test')
    template_ids = unique_ids(template, 'template')
    if train_ids & test_ids:
        raise ValueError(f'train/test overlapping IDs: {sorted(train_ids & test_ids)[:10]}')
    if len(test_ids) != expected_rows or len(template_ids) != expected_rows:
        raise ValueError(f'test/template counts {len(test_ids)}/{len(template_ids)}; expected {expected_rows}')
    if test_ids != template_ids:
        raise ValueError(f'template IDs: missing={sorted(test_ids-template_ids)[:10]}, '
                         f'extra={sorted(template_ids-test_ids)[:10]}')


def describe(dataset):
    from .splits import normalize_title
    papers, labels = dataset.papers, dataset.labels
    doi = Counter(p.doi for p in papers if p.doi)
    titles = Counter(normalize_title(p.title) for p in papers)
    result = {
        'schema': list(COLUMNS) + (['Label'] if labels is not None else []),
        'rows': len(papers), 'unique_ids': len({p.id for p in papers}),
        'venues': dict(sorted(Counter(p.venue for p in papers).items())),
        'missing': {k: sum(not str(getattr(p, k)).strip() for p in papers) for k in COLUMNS},
        'duplicate_doi_excess': sum(n-1 for n in doi.values()),
        'repeated_dois': {k: n for k, n in sorted(doi.items()) if n > 1},
        'repeated_title_groups': sum(n > 1 for n in titles.values()),
        'repeated_title_rows': sum(n for n in titles.values() if n > 1),
    }
    if labels is not None:
        result['labels'] = dict(sorted(Counter(str(v) for v in labels.values()).items()))
        result['venue_means'] = {v: round(sum(labels[p.id] for p in papers if p.venue == v)/n, 2)
                                 for v, n in result['venues'].items()}
    return result


def validate_data(config, paths=None):
    paths = INPUTS if paths is None else paths
    train = load_papers(paths['train.csv'], True)
    test = load_papers(paths['test_formatted.csv'])
    template = load_template(paths['Submission.csv'])
    check_identities(train, test, template)
    observed = {'train': describe(train), 'test': describe(test)}
    discrepancies = []
    for name, expected in config['expectations'].items():
        for key, value in expected.items():
            if observed[name][key] != value:
                discrepancies.append({'dataset': name, 'field': key, 'expected': value,
                                      'observed': observed[name][key]})
    train_titles = {p.title for p in train.papers}
    from .splits import normalize_title
    title_overlap = sorted({normalize_title(t) for t in train_titles} &
                           {normalize_title(p.title) for p in test.papers})
    return {'observed': observed, 'template': {'schema': ['id', 'priority'], 'rows': len(template),
            'id_set_equal': True}, 'train_test_id_overlap': 0,
            'normalized_train_test_title_overlap': title_overlap,
            'checksums': {k: sha256(v) for k, v in paths.items()},
            'expectation_discrepancies': discrepancies}
