"""Small synthetic development protocol for real-dispatcher and fold tests."""
from types import SimpleNamespace

import numpy as np

from reading_priority.classical import DevelopmentLabels
from reading_priority.embeddings import EmbeddingStore, TitlePool


def nested_fixture():
    papers = tuple(SimpleNamespace(id=f'p{i:02}', title=f'Logic reasoning topic {i}',
                                   venue=('lics' if i % 2 else 'kr'), year=2020+i)
                   for i in range(17))
    reserved = frozenset({'p16'})
    labels = {p.id: (i % 5) + 1 for i, p in enumerate(papers)}
    context = SimpleNamespace(papers=papers, reserved=reserved,
                              guard=DevelopmentLabels.from_mapping(labels, reserved))
    pool = TitlePool(tuple((p.id, p.title) for p in papers[:-1]), reserved,
                     frozenset({'logic reasoning topic 16'}))
    rng = np.random.default_rng(17)
    matrix = rng.normal(size=(16, 768)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    store = EmbeddingStore(pool, {'mpnet': matrix.copy(), 'bge': matrix.copy()},
                           pool.ids, pool.fingerprints, 'synthetic-only')
    ids = [p.id for p in papers[:12]]
    inner = []
    for index in range(3):
        valid = ids[4*index:4*index+4]
        inner.append({'id': f'fixture-inner-{index}', 'train_ids': [i for i in ids if i not in valid],
                      'validation_ids': valid})
    outer = {'id': 'fixture-outer', 'role': 'development-matched',
             'train_ids': ids, 'validation_ids': [p.id for p in papers[12:16]]}
    return context, store, inner, outer


def reporting_fixture():
    from copy import deepcopy
    from reading_priority.semantic import OUTER_ORDER, families, protocol_defaults, run_outer
    context, store, parts, outer = nested_fixture()
    config = protocol_defaults()
    one = run_outer(context, outer, parts, store, config, controls=True)
    family_rows = {name: [] for name in families(config)}
    control_rows = {r: [] for r in config['representations']}
    comparator, nested = [], []
    for index, outer_id in enumerate(OUTER_ORDER):
        role = 'development-matched' if index < 5 else 'development-general'
        for name, row in one['families'].items():
            family_rows[name].append({**deepcopy(row), 'outer_id': outer_id, 'role': role})
        for name, row in one['controls'].items():
            control_rows[name].append({**deepcopy(row), 'outer_id': outer_id, 'role': role})
        comparator.append(deepcopy(family_rows['ridge/char'][-1]))
        nested.append({**deepcopy(one['nested_winner']), 'outer_id': outer_id, 'role': role})
    result = {
        'schema_version': 1, 'complete': True, 'configuration': config,
        'configuration_checksum': 'synthetic-only', 'identity': {'synthetic_only': True},
        'families': [{'family_id': name, 'complete': True, 'outer_results': rows}
                     for name, rows in family_rows.items()],
        'controls': [{'family_id': f'control/{name}', 'outer_results': rows,
                       'in_candidate_search': False} for name, rows in control_rows.items()],
        'references': {
            'comparator': {'family_id': 'multiclass-logistic/char', 'outer_results': comparator},
            'classical_nested_winner': {'family_id': 'classical-nested-winner', 'outer_results': comparator},
        },
        'nested_winner': {'family_id': 'semantic-nested-winner', 'outer_results': nested},
        'runtime': {'synthetic_only': True},
    }
    return result, config, context
