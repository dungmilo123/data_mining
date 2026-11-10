import csv
import io
import tempfile
import unittest
from pathlib import Path
from reading_priority.data import (COLUMNS, Dataset, Paper, check_identities, load_template,
                                   parse_papers, unique_ids)


def csv_text(rows, header=(*COLUMNS, 'Label')):
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(header)
    w.writerows(rows)
    return out.getvalue()


class DataTests(unittest.TestCase):
    def row(self, **changes):
        r = dict(zip((*COLUMNS, 'Label'), ('001', 'Title', 'kr', '2020', 'NA', 'doi', '5')))
        r.update(changes)
        return list(r.values())

    def test_valid_identity_missing_and_label_separation(self):
        d = parse_papers(csv_text([self.row(), self.row(id='2', authors='  ')]), True)
        self.assertEqual(d.papers[0].id, '001')
        self.assertEqual(d.papers[0].authors, 'NA')
        self.assertEqual(d.papers[1].authors, '')
        self.assertIsInstance(d.papers[0].year, int)
        self.assertEqual(d.labels, {'001': 5, '2': 5})
        self.assertFalse(hasattr(d.papers[0], 'Label'))
        self.assertEqual(len(d.papers), 2)  # same DOI remains two records
        self.assertIsNone(parse_papers(csv_text([self.row()[:-1]], COLUMNS)).labels)

    def test_reordered_header(self):
        header = tuple(reversed((*COLUMNS, 'Label')))
        d = parse_papers(csv_text([list(reversed(self.row()))], header), True)
        self.assertEqual(d.papers[0].id, '001')

    def test_invalid_shapes(self):
        for header, rows in [(COLUMNS, [self.row()]),
                             ((*COLUMNS, 'id'), [self.row()]),
                             ((*COLUMNS, 'oops'), [self.row()]),
                             ((*COLUMNS, 'Label'), [self.row()[:-1]]),
                             ((*COLUMNS, 'Label'), [self.row()+['extra']])]:
            with self.subTest(header=header, rows=rows), self.assertRaises(ValueError):
                parse_papers(csv_text(rows, header), True)
        with self.assertRaisesRegex(ValueError, 'malformed CSV'):
            parse_papers(','.join(COLUMNS)+'\n"unclosed')

    def test_invalid_fields(self):
        for key, values in {'id': ['', ' '], 'title': ['', ' '], 'venue': [''],
                            'year': ['', '2020.0', 'x', ' 2020'],
                            'Label': ['', '1.0', 'True', '0', '6', 'NaN']}.items():
            for val in values:
                with self.subTest(key=key, val=val), self.assertRaisesRegex(ValueError, key):
                    parse_papers(csv_text([self.row(**{key: val})]), True)
        with self.assertRaisesRegex(ValueError, 'duplicate ids'):
            parse_papers(csv_text([self.row(), self.row()]), True)

    def test_identity_contract(self):
        train = Dataset((Paper('t', 'T', 'kr', 2020, '', 'x'),), {'t': 1})
        test = Dataset(tuple(Paper(str(i), 'T', 'kr', 2020, '', 'x') for i in range(596)), None)
        template = [{'id': p.id, 'priority': '0'} for p in reversed(test.papers)]
        check_identities(train, test, template)
        for bad in [template[:-1], template+[template[0]],
                    [{'id': 'new', 'priority': '0'}]+template[1:]]:
            with self.assertRaises(ValueError):
                check_identities(train, test, bad)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            check_identities(Dataset((test.papers[0],), {'0': 1}), test, template)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            unique_ids([{'id': '1'}, {'id': '1'}], 'fixture')

    def test_template_priorities(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'template.csv'
            for token in ['-1', 'nan', 'inf', 'oops', 'True', '']:
                p.write_text(f'id,priority\n001,{token}\n')
                with self.subTest(token=token), self.assertRaises(ValueError):
                    load_template(p)
            p.write_text('id,priority\n001,0\n002,1.5\n')
            self.assertEqual(load_template(p)[0]['id'], '001')

    def test_report_and_metadata_discrepancy(self):
        from reading_priority.data import INPUTS, validate_data
        config = {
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
            }
        }
        original = validate_data(config)
        self.assertEqual(original['expectation_discrepancies'], [])
        self.assertEqual(original['observed']['train']['duplicate_doi_excess'], 38)
        self.assertEqual(original['observed']['test']['duplicate_doi_excess'], 1)
        self.assertEqual(original['observed']['train']['repeated_title_groups'], 6)
        self.assertEqual(set(original['checksums']), set(INPUTS))
        with tempfile.TemporaryDirectory() as tmp:
            altered = Path(tmp)/'test.csv'
            text = INPUTS['test_formatted.csv'].read_text()
            altered.write_text(text.replace(',kr,', ',other,', 1))
            report = validate_data(config, {**INPUTS, 'test_formatted.csv': altered})
            discrepancy = report['expectation_discrepancies'][0]
            self.assertEqual(discrepancy['field'], 'venues')
            self.assertNotEqual(discrepancy['expected'], discrepancy['observed'])
            self.assertEqual(altered.read_text(), text.replace(',kr,', ',other,', 1))
