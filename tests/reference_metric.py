"""Independent valid-case oracle; no production scoring/sorting helpers imported."""
import hashlib
import json
import math
import random


def reference(truth, predictions):
    labels = dict(truth)
    # Explicit comparison sort is deliberately separate from production key sorting.
    selected = []
    for identity, priority in predictions:
        if priority == 0:
            continue
        position = 0
        while position < len(selected):
            other_id, other_priority = selected[position]
            if priority > other_priority or (priority == other_priority and identity < other_id):
                break
            position += 1
        selected.insert(position, (identity, priority))
    numerator, denominator, recovered, worthwhile = 0.0, 0.0, 0, 0
    for _, label in truth:
        if label > 1:
            worthwhile += 1
    for index, (identity, _) in enumerate(selected):
        discount = 1 / math.log(index+2, 2)
        numerator += discount*(labels[identity]-1)/4
        denominator += discount
        if labels[identity] > 1:
            recovered += 1
    q = numerator/denominator if denominator else 0.0
    r = recovered/worthwhile if worthwhile else 0.0
    return {'q': q, 'r': r, 'score': 2*q*r/(q+r) if q and r else 0.0,
            'n_selected': len(selected), 'selection_fraction': len(selected)/len(truth) if truth else 0.0,
            'n_worthwhile_recovered': recovered}


def synthetic_cases(seed, cases):
    rng = random.Random(seed)
    for case in range(cases):
        size = rng.randrange(61)
        identities = ['001', '1', '999', '1000'][:size]
        identities += [f'x{i}' for i in range(max(0, size-4))]
        truth = [(i, rng.randrange(1, 6)) for i in identities]
        predictions = [(i, rng.choice([0, 0, .25, 1, 1, 2, 4.5])) for i in identities]
        rng.shuffle(predictions)
        yield truth, predictions


def verify(seed=20261023, cases=1000, *, scorer):
    if cases < 1000:
        raise ValueError('verification requires at least 1000 cases')
    digest = hashlib.sha256()
    for number, (truth, predictions) in enumerate(synthetic_cases(seed, cases)):
        digest.update(json.dumps([truth, predictions], separators=(',', ':')).encode())
        expected = reference(truth, predictions)
        actual = scorer(truth, predictions)
        for field, value in expected.items():
            got = getattr(actual, field)
            if field.startswith('n_'):
                valid = got == value
            else:
                valid = math.isclose(got, value, rel_tol=1e-12, abs_tol=1e-12)
            if not valid:
                raise ValueError(f'evaluator disagreement case {number} {field}: {got} != {value}')
    return {'seed': seed, 'cases': cases, 'case_fingerprint': digest.hexdigest(),
            'relative_tolerance': 1e-12, 'absolute_tolerance': 1e-12, 'verified': True}
