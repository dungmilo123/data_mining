import copy
import json
import unittest
from collections import Counter
from dataclasses import replace
from reading_priority.data import INPUTS, Paper, load_papers, sha256
from reading_priority.splits import (NORMALIZATION, Infeasible, SearchExhausted, assign,
    fingerprint, generate_manifest, normalize_title, replay_manifest, title_groups, validate_config)


def papers(titles, venues=None):
    return tuple(Paper(str(i), title, venues[i] if venues else 'kr', 2020, '', 'x')
                 for i, title in enumerate(titles))


class SplitTests(unittest.TestCase):
    def config(self):
        return {
            'version': 1,
            'size': 298,
            'quotas': {'cav': 109, 'lics': 94, 'kr': 76, 'lpnmr': 19, 'iclp': 0},
            'roles': {
                'reserved-final': [10000],
                'development-matched': [0, 1, 2, 3, 4],
                'development-general': [100, 101, 102, 103, 104],
            },
            'random_policy_seed_offset': 200000,
            'search_budget': 100000,
            'expectations': {
                'train': {
                    'rows': 2494,
                    'labels': {'1': 903, '2': 514, '3': 438, '4': 367, '5': 272},
                    'venues': {'cav': 657, 'lics': 604, 'kr': 661, 'lpnmr': 116, 'iclp': 456},
                    'missing': {'id': 0, 'title': 0, 'venue': 0, 'year': 0, 'authors': 192, 'doi': 0},
                    'venue_means': {'cav': 2.12, 'lics': 1.94, 'kr': 2.73, 'lpnmr': 3.14, 'iclp': 2.94},
                },
                'test': {
                    'rows': 596,
                    'venues': {'cav': 221, 'lics': 187, 'kr': 151, 'lpnmr': 37},
                    'missing': {'id': 0, 'title': 0, 'venue': 0, 'year': 0, 'authors': 41, 'doi': 0},
                },
            },
        }

    def test_normalization_groups_and_order(self):
        self.assertEqual(normalize_title('  ＡＢＣ:  Paper! '), 'abc paper')
        self.assertEqual(normalize_title('Straße'), 'strasse')
        for text in ['', '!!', '  ']:
            with self.assertRaisesRegex(ValueError, 'empty normalized'):
                normalize_title(text)
        ps = papers(['X!', 'x', 'Other'], ['kr', 'iclp', 'cav'])
        self.assertEqual(title_groups(ps), title_groups(ps[::-1]))
        self.assertEqual(len(title_groups(ps)['x']), 2)
        train, valid = assign(ps, 2, 1)
        self.assertEqual(set(valid), {'0', '1'})
        self.assertEqual(train, ['2'])

    def test_exact_groups_feasible_and_impossible(self):
        ps = papers(['joint', 'joint', 'x', 'y'], ['kr', 'cav', 'kr', 'cav'])
        for seed in range(10):
            train, valid = assign(ps, 2, seed, {'kr': 1, 'cav': 1})
            self.assertEqual(len(valid), 2)
            self.assertEqual(set(train) | set(valid), {p.id for p in ps})
            self.assertEqual(assign(ps[::-1], 2, seed, {'kr': 1, 'cav': 1}), (train, valid))
            self.assertEqual(('0' in valid), ('1' in valid))
        with self.assertRaises(Infeasible):
            assign(papers(['x', 'x', 'y', 'y']), 3, 1)
        with self.assertRaises(Infeasible):
            assign(papers(['joint', 'joint'], ['kr', 'cav']), 1, 1, {'kr': 1, 'cav': 0})
        with self.assertRaises(Infeasible):
            assign(ps, 5, 1)
        with self.assertRaises(Infeasible):
            assign(ps, 2, 1, {'unknown': 2})
        with self.assertRaises(Infeasible):
            assign(ps, 3, 1, {'kr': 3, 'cav': 0})
        with self.assertRaises(SearchExhausted):
            assign(ps, 2, 1, search_budget=1)
        with self.assertRaises(ValueError):
            assign(ps, 2, 1, {'kr': 1})
        for value in [-1, 1.5, True]:
            with self.assertRaises(ValueError):
                assign(ps, 2, 1, {'kr': value, 'cav': 2})

    def test_configuration(self):
        c = self.config()
        self.assertEqual(validate_config(c), c)
        self.assertEqual(c['roles']['reserved-final'], [10000])
        self.assertEqual(c['roles']['development-matched'], list(range(5)))
        self.assertEqual(c['roles']['development-general'], list(range(100, 105)))
        for key, value in [('size', 0), ('size', True), ('roles', {'other': [1]}),
                           ('search_budget', 0), ('random_policy_seed_offset', -1),
                           ('version', True), ('expectations', []), ('quotas', {'kr': 298})]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config({**c, key: value})
        for bad in [[True], [-1], [], [1.5], [0, 0]]:
            broken = copy.deepcopy(c)
            broken['roles']['development-matched'] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_config(broken)
        broken = copy.deepcopy(c)
        broken['quotas']['kr'] += 1
        with self.assertRaises(ValueError):
            validate_config(broken)

    def test_full_manifest_replay_and_label_boundary(self):
        c = self.config()
        data = load_papers(INPUTS['train.csv'], True)
        checksums = {k: sha256(v) for k, v in INPUTS.items()}
        cs = fingerprint(c)
        manifest = generate_manifest(data.papers, c, checksums, cs)
        self.assertEqual(manifest, generate_manifest(data.papers[::-1], c, checksums, cs))
        self.assertEqual(manifest, replay_manifest(manifest, data.papers, c, checksums, cs))
        data.labels.update({k: 1 for k in data.labels})
        self.assertEqual(manifest, generate_manifest(data.papers, c, checksums, cs))
        self.assertFalse(any(hasattr(p, 'Label') for p in data.papers))
        final = set(manifest['partitions'][0]['validation_ids'])
        for part in manifest['partitions']:
            self.assertEqual(len(part['validation_ids']), 298)
            self.assertFalse(set(part['train_ids']) & set(part['validation_ids']))
            if part['role'] != 'reserved-final':
                self.assertEqual(len(part['train_ids']), 1898)
                self.assertFalse(final & set(part['pool_ids']))
            if part['role'] != 'development-general':
                self.assertEqual(part['validation_venues'], c['quotas'])
                self.assertEqual(part['train_venues']['iclp'], 456)
            valid = set(part['validation_ids'])
            for group in title_groups(data.papers).values():
                self.assertIn(len(valid & {p.id for p in group}), [0, len(group)])
        for bad_checks, bad_c, bad_cs, bad_p in [
            ({**checksums, 'train.csv': 'changed'}, c, cs, data.papers),
            (checksums, {**c, 'search_budget': 50000}, cs, data.papers),
            (checksums, c, 'changed', data.papers),
            (checksums, c, cs, (replace(data.papers[0], year=1999),)+data.papers[1:])]:
            with self.assertRaisesRegex(ValueError, 'replay'):
                replay_manifest(manifest, bad_p, bad_c, bad_checks, bad_cs)
        changed = copy.deepcopy(manifest)
        changed['partitions'][1]['validation_ids'].reverse()
        with self.assertRaisesRegex(ValueError, 'replay'):
            replay_manifest(changed, data.papers, c, checksums, cs)
