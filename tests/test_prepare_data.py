import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from reading_priority.data import INPUTS, sha256

spec = importlib.util.spec_from_file_location('prepare_data', Path(__file__).resolve().parents[1]/'scripts/prepare_data.py')
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


class PreparationTests(unittest.TestCase):
    def test_supported_escapes(self):
        self.assertEqual(prep.rtf_unescape(r"caf\'e9 \u945? \{x\} \\"), 'café α {x} \\')
        self.assertEqual(prep.extract_body('{\\rtf1 id,title\\\n\\u-10179?\\u-8704?}'), 'id,title\n😀')
        self.assertEqual(prep.rtf_unescape('a\\\r\nb\\par c\\tab d'), 'a\nb\nc\td')

    def test_unicode_fallbacks(self):
        self.assertEqual(prep.rtf_unescape(r"\u945x"), 'α')
        self.assertEqual(prep.rtf_unescape(r"\u233\'e9"), 'é')
        self.assertEqual(prep.rtf_unescape(r"\uc0\u945"), 'α')
        for text in [r"\u", r"\uc2\u945??", r"\u945", r"\u945\par ", '{scoped}']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                prep.rtf_unescape(text)

    def test_malformed(self):
        for text in ['{\\rtf1 id,title', '{\\rtf1 id,title}}', '{\\rtf1 no header}',
                     "{\\rtf1 id,title\\'zz}", '{\\rtf1 id,title\\!}',
                     '{\\rtf1 id,title\\u999999?}', '{\\rtf1 id,title\\u-10179?}']:
            with self.subTest(text=text), self.assertRaises((ValueError, UnicodeError)):
                prep.extract_body(text)
        with self.assertRaises(ValueError):
            prep.parse_csv('id,title,venue,year,authors,doi\na,t,kr,2020,,,extra')

    def test_sources_and_atomic_failure(self):
        before = {k: sha256(v) for k, v in INPUTS.items()}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'decoded.csv'
            self.assertEqual(prep.prepare(prep.DEFAULT_SRC, out), 596)
            first = out.read_bytes()
            prep.prepare(prep.DEFAULT_SRC, out)
            self.assertEqual(first, out.read_bytes())
            prep.prepare(prep.DEFAULT_SRC, out, True)
            with patch.object(prep.os, 'replace', side_effect=OSError('simulated failure')):
                with self.assertRaises(OSError):
                    prep.prepare(prep.DEFAULT_SRC, out)
            self.assertEqual(first, out.read_bytes())
            self.assertEqual(list(Path(tmp).iterdir()), [out])
            malformed = Path(tmp)/'malformed.rtf'
            malformed.write_text('{\\rtf1 broken')
            with self.assertRaises(ValueError):
                prep.prepare(malformed, out)
            self.assertEqual(first, out.read_bytes())
        self.assertEqual(before, {k: sha256(v) for k, v in INPUTS.items()})

    def test_protected_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ['train.csv', 'Test.csv', 'Submission.csv']:
                target = INPUTS[name]
                with self.assertRaisesRegex(ValueError, 'protected'):
                    prep.prepare(prep.DEFAULT_SRC, target)
                alias = Path(tmp)/name
                alias.symlink_to(target)
                with self.assertRaisesRegex(ValueError, 'protected'):
                    prep.prepare(prep.DEFAULT_SRC, alias)
                alias.unlink()
                alias.hardlink_to(target)
                with self.assertRaisesRegex(ValueError, 'protected'):
                    prep.prepare(prep.DEFAULT_SRC, alias)
