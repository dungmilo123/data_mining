"""Stage-specific populations and explicit label boundaries.

The ordinary development workflow keeps rejecting reserved identities.  This
module adds finalizer scopes whose allowed membership is declared before any
fit or prediction.  Confirmation truth may be opened only after a prediction
seal; submission truth is limited to the 2,494 training targets.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..data import INPUTS, ROOT, load_papers
from ..splits import normalize_title
from .config import FinalizationError


@dataclass(frozen=True)
class PhasePopulation:
    phase: str
    fit_ids: tuple[str, ...]
    predict_ids: tuple[str, ...]
    reserved_ids: frozenset
    test_ids: frozenset
    fit_labels: dict

    @property
    def labels(self):
        return self.fit_labels

    @property
    def all_ids(self):
        return frozenset(self.fit_ids) | frozenset(self.predict_ids)

    def require_fit(self, ids):
        ids = tuple(ids)
        unknown = [identity for identity in ids if identity not in set(self.fit_ids)]
        if unknown:
            raise FinalizationError(
                f'{self.phase}: out-of-population fit IDs: {unknown[:10]}')
        return ids

    def require_predict(self, ids):
        ids = tuple(ids)
        unknown = [identity for identity in ids if identity not in set(self.predict_ids)]
        if unknown:
            raise FinalizationError(
                f'{self.phase}: out-of-population prediction IDs: {unknown[:10]}')
        return ids

    def labels_for_fit(self, ids):
        self.require_fit(ids)
        return {identity: self.fit_labels[identity] for identity in ids}


def records_by_id(papers):
    records = {paper.id: paper for paper in papers}
    if len(records) != len(papers):
        raise FinalizationError('duplicate training metadata IDs')
    return records


def title_groups(papers):
    groups = {}
    for paper in papers:
        groups.setdefault(normalize_title(paper.title), []).append(paper.id)
    return groups


def _reserved(manifest):
    finals = [partition for partition in manifest['partitions']
              if partition['role'] == 'reserved-final']
    if len(finals) != 1:
        raise FinalizationError('manifest must contain exactly one reserved-final role')
    return tuple(finals[0]['validation_ids'])


def _check_group_disjoint(records, left_ids, right_ids, phase):
    groups = title_groups(records.values())
    left = {normalize_title(records[i].title) for i in left_ids}
    right = {normalize_title(records[i].title) for i in right_ids}
    overlap = sorted(left & right)
    if overlap:
        raise FinalizationError(f'{phase}: normalized-title group crosses boundary: {overlap[:5]}')
    for key, members in groups.items():
        if set(members) & set(left_ids) and set(members) & set(right_ids):
            raise FinalizationError(f'{phase}: intact title group divided: {key}')


def development_population(manifest, papers, train_labels, outer_id):
    records = records_by_id(papers)
    partition = next((part for part in manifest['partitions']
                      if part['id'] == outer_id), None)
    if partition is None or partition['role'] not in (
            'development-matched', 'development-general'):
        raise FinalizationError(f'unknown development partition {outer_id!r}')
    fit_ids = tuple(partition['train_ids'])
    predict_ids = tuple(partition['validation_ids'])
    reserved = frozenset(_reserved(manifest))
    if set(fit_ids) & reserved or set(predict_ids) & reserved:
        raise FinalizationError(f'{outer_id}: reserved record in development boundary')
    _check_group_disjoint(records, fit_ids, predict_ids, outer_id)
    if set(fit_ids) | set(predict_ids) != set(records) - set(reserved):
        raise FinalizationError(f'{outer_id}: development complement is not full')
    labels = {identity: train_labels[identity] for identity in fit_ids}
    return PhasePopulation(outer_id, fit_ids, predict_ids, reserved, frozenset(),
                           labels)


def confirmation_population(manifest, papers, train_labels):
    records = records_by_id(papers)
    reserved = frozenset(_reserved(manifest))
    fit_ids = tuple(sorted(set(records) - set(reserved)))
    predict_ids = tuple(sorted(reserved))
    if len(fit_ids) != 2196 or len(predict_ids) != 298:
        raise FinalizationError(
            f'confirmation population must be 2,196/298; observed {len(fit_ids)}/{len(predict_ids)}')
    _check_group_disjoint(records, fit_ids, predict_ids, 'confirmation')
    if not set(fit_ids).isdisjoint(reserved):
        raise FinalizationError('confirmation fit contains a reserved label')
    if not set(predict_ids).issubset(set(records)):
        raise FinalizationError('confirmation prediction IDs are absent from metadata')
    labels = {identity: train_labels[identity] for identity in fit_ids}
    if any(identity in labels for identity in predict_ids):
        raise FinalizationError('confirmation labels include reserved records')
    return PhasePopulation('confirmation', fit_ids, predict_ids, reserved, frozenset(),
                           labels)


def submission_population(papers, test_papers, train_labels):
    records = records_by_id(papers)
    test = records_by_id(test_papers)
    fit_ids = tuple(sorted(records))
    predict_ids = tuple(sorted(test))
    if len(fit_ids) != 2494 or len(predict_ids) != 596:
        raise FinalizationError(
            f'submission population must be 2,494/596; observed {len(fit_ids)}/{len(predict_ids)}')
    if set(fit_ids) & set(predict_ids):
        raise FinalizationError('submission training and test IDs overlap')
    _check_group_disjoint(records, fit_ids, (), 'submission-train')
    labels = {identity: train_labels[identity] for identity in fit_ids}
    return PhasePopulation('submission', fit_ids, predict_ids, frozenset(),
                           frozenset(predict_ids), labels)


def load_train_labels(path=None):
    dataset = load_papers(path or INPUTS['train.csv'], True)
    labels = dict(dataset.labels)
    return dataset.papers, labels


def final_truth(papers, labels, population):
    """Open reserved labels only through an explicit consumed/sealed gate."""
    if population.phase != 'confirmation':
        raise FinalizationError('final truth is defined only for confirmation')
    return {identity: labels[identity] for identity in population.predict_ids}


def label_mapping(papers):
    dataset = load_papers(INPUTS['train.csv'], True)
    return {paper.id: dataset.labels[paper.id] for paper in papers}
