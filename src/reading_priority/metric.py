"""Exact Evaluation-page transcription in repository AGENTS/README.

Accept (id, label) and (id, priority) record sequences, not pre-collapsed maps,
so duplicate identities are detected. Exact nonempty string IDs must match.
Labels are integers 1–5; priorities are finite nonnegative reals; bool is invalid.
Zero excludes; positive ties use lexical ID order. Q averages discounted gains
only over selected ranks; R retains the entire split's worthwhile denominator.
The immutable six-field result also reports selection and recovery diagnostics.
No feature/model/test imports; inputs are never modified.
"""
from dataclasses import dataclass
import math
from numbers import Integral, Real


@dataclass(frozen=True)
class Evaluation:
    score: float
    q: float
    r: float
    n_selected: int
    selection_fraction: float
    n_worthwhile_recovered: int


def _records(records, kind):
    result = {}
    for identity, value in records:
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError(f'{kind}: id must be a nonempty string')
        if identity in result:
            raise ValueError(f'{kind}: duplicate id {identity!r}')
        if kind == 'truth':
            valid = not isinstance(value, bool) and isinstance(value, Integral) and 1 <= value <= 5
        else:
            valid = (not isinstance(value, bool) and isinstance(value, Real)
                     and math.isfinite(value) and value >= 0)
        if not valid:
            raise ValueError(f'{kind}: invalid value for {identity!r}: {value!r}')
        result[identity] = value
    return result


def evaluate(truth, predictions):
    labels = _records(truth, 'truth')
    priorities = _records(predictions, 'predictions')
    if labels.keys() != priorities.keys():
        raise ValueError(f'prediction IDs: missing={sorted(labels.keys()-priorities.keys())}, '
                         f'extra={sorted(priorities.keys()-labels.keys())}')
    selected = sorted((i for i in priorities if priorities[i] > 0),
                      key=lambda i: (-priorities[i], i))
    weights = [1/math.log2(rank+1) for rank in range(1, len(selected)+1)]
    q = (math.fsum(w*(labels[i]-1)/4 for w, i in zip(weights, selected))/math.fsum(weights)
         if selected else 0.0)
    recovered = sum(labels[i] > 1 for i in selected)
    total = sum(y > 1 for y in labels.values())
    r = recovered/total if total else 0.0
    score = 2*q*r/(q+r) if q > 0 and r > 0 else 0.0
    return Evaluation(score, q, r, len(selected), len(selected)/len(labels) if labels else 0.0, recovered)
