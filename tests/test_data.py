"""Dataset checksums, loaders and the submission contract (reading_priority.data)."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from reading_priority import data

MISSING = [n for n in data.SHA256 if not (data.DATASETS / n).exists()]
SKIP = unittest.skipIf(MISSING, f"datasets/ files missing: {MISSING} (see datasets/README.md)")


@SKIP
class DatasetTests(unittest.TestCase):
    def test_checksums(self):
        for name, digest in data.SHA256.items():
            with self.subTest(file=name):
                self.assertEqual(data.sha256(data.DATASETS / name), digest)

    def test_loaders(self):
        tr, te = data.load_train(), data.load_test()
        self.assertEqual(tr.shape[0], data.N_TRAIN)
        self.assertEqual(te.shape[0], data.N_TEST)
        self.assertIn(data.LABEL, tr.columns)
        self.assertNotIn(data.LABEL, te.columns)
        self.assertTrue(set(data.RAW_COLUMNS) <= set(tr.columns) and set(data.RAW_COLUMNS) <= set(te.columns))
        self.assertTrue(tr[data.LABEL].between(1, 5).all())
        raw_tr = pd.read_csv(data.TRAIN_CSV)
        self.assertTrue((tr["id"].to_numpy() == raw_tr["id"].to_numpy()).all())
        self.assertTrue((te["id"].to_numpy() == data.test_ids().to_numpy()).all())
        self.assertFalse(set(tr["id"]) & set(te["id"]))

    def test_load_frames_row_space(self):
        tr, te = data.load_frames()
        self.assertEqual(list(tr["row"]), list(range(data.N_TRAIN)))
        self.assertEqual(list(te["row"]), list(range(data.N_TRAIN, data.N_TRAIN + data.N_TEST)))


@SKIP
class SubmissionValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = data.test_ids()

    def valid(self):
        pri = np.linspace(10, 0.01, len(self.ids))
        pri[::3] = 0.0
        return pd.DataFrame({"id": self.ids, "priority": pri})

    def assertRejected(self, sub, **kw):
        with self.assertRaises(AssertionError):
            data.validate_submission(sub, **kw)

    def test_accepts_valid(self):
        data.validate_submission(self.valid())
        data.validate_submission(self.valid(), distinct=True)

    def test_rejects_bad_header(self):
        self.assertRejected(self.valid().rename(columns={"priority": "score"}))
        self.assertRejected(self.valid()[["priority", "id"]])
        self.assertRejected(self.valid().assign(extra=1))

    def test_rejects_missing_id(self):
        self.assertRejected(self.valid().iloc[1:])

    def test_rejects_duplicate_id(self):
        sub = self.valid()
        sub.loc[1, "id"] = sub.loc[0, "id"]
        self.assertRejected(sub)

    def test_rejects_extra_row(self):
        sub = self.valid()
        self.assertRejected(pd.concat([sub, sub.iloc[:1]], ignore_index=True))
        self.assertRejected(pd.concat([sub, pd.DataFrame({"id": [10**9], "priority": [1.0]})], ignore_index=True))

    def test_rejects_wrong_order(self):
        sub = self.valid()
        self.assertRejected(sub.iloc[[1, 0] + list(range(2, len(sub)))].reset_index(drop=True))

    def test_rejects_bad_values(self):
        for bad in (np.nan, np.inf, -np.inf, -0.5, 10.5):
            with self.subTest(value=bad):
                sub = self.valid()
                sub.loc[5, "priority"] = bad
                self.assertRejected(sub)

    def test_distinct_rejects_tied_positives(self):
        sub = self.valid()
        sub.loc[1, "priority"] = sub.loc[2, "priority"] = 5.0
        data.validate_submission(sub)  # ties are allowed by Kaggle
        self.assertRejected(sub, distinct=True)

    def test_write_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = data.write_submission(self.valid(), Path(tmp) / "sub" / "x.csv")
            back = pd.read_csv(path)
            self.assertEqual(path.read_text(encoding="utf-8").splitlines()[0], "id,priority")
            data.validate_submission(back)
            bad = Path(tmp) / "bad.csv"
            with self.assertRaises(AssertionError):
                data.write_submission(self.valid().iloc[1:], bad)
            self.assertFalse(bad.exists())

    def test_container_csv_guard(self):
        """write_container_csv: same bytes as write_submission; the committed file only changes on an
        md5 match or with force; any other path is always written."""
        sub, other = self.valid(), self.valid().assign(priority=lambda d: d.priority / 2)
        with tempfile.TemporaryDirectory() as tmp:
            ref = data.write_submission(sub, Path(tmp) / "ref.csv")
            committed = Path(tmp) / "model" / "m.csv"
            expected = data.md5(ref)
            path, digest = data.write_container_csv(sub, committed, committed, expected)  # not there yet
            self.assertEqual((digest, data.md5(path)), (expected, expected))
            self.assertEqual(path.read_bytes(), ref.read_bytes())
            path, digest = data.write_container_csv(sub, committed, committed, expected)  # same md5: allowed
            self.assertEqual(digest, expected)
            with self.assertRaises(SystemExit) as e:  # other md5 onto the committed file: refused
                data.write_container_csv(other, committed, committed, expected)
            self.assertIn("--out", str(e.exception.code))
            self.assertEqual(data.md5(committed), expected)  # untouched
            elsewhere = Path(tmp) / "out" / "m.csv"
            _, digest = data.write_container_csv(other, elsewhere, committed, expected)  # --out: written
            self.assertNotEqual(digest, expected)
            self.assertEqual(data.md5(elsewhere), digest)
            with contextlib.redirect_stdout(io.StringIO()) as log:
                _, digest = data.write_container_csv(other, committed, committed, expected, force=True)
            self.assertEqual(data.md5(committed), digest)
            self.assertIn(f"{expected} -> {digest}", log.getvalue())
            with self.assertRaises(AssertionError):  # validation still comes first
                data.write_container_csv(sub.iloc[1:], elsewhere, committed, expected)

    def test_container_csv_fallback(self):
        """A refused result with `fallback` (run.py train/fit) is saved there, the committed file stays
        unchanged and the run still exits with an error; guard_notice announces it up front."""
        sub, other = self.valid(), self.valid().assign(priority=lambda d: d.priority / 2)
        with tempfile.TemporaryDirectory() as tmp:
            committed = Path(tmp) / "model" / "m.csv"
            fallback = Path(tmp) / "art" / "csv" / "m.csv"
            elsewhere = Path(tmp) / "out" / "m.csv"
            self.assertIsNone(data.guard_notice(committed, committed, "x", fallback=fallback))  # no file yet
            _, expected = data.write_container_csv(sub, committed, committed, "unused")  # creates it
            note = data.guard_notice(committed, committed, expected, fallback=fallback)
            self.assertIn(str(fallback), note)
            self.assertIn("--force", data.guard_notice(committed, committed, expected, force=True))
            self.assertIsNone(data.guard_notice(elsewhere, committed, expected, fallback=fallback))
            with contextlib.redirect_stdout(io.StringIO()) as log, self.assertRaises(SystemExit) as e:
                data.write_container_csv(other, committed, committed, expected, fallback=fallback)
            self.assertNotEqual(e.exception.code, 0)
            self.assertIn(str(fallback), str(e.exception.code))
            self.assertIn(str(fallback), log.getvalue())
            self.assertEqual(data.md5(committed), expected)  # untouched
            self.assertEqual(fallback.read_bytes(), data.submission_bytes(other))
            self.assertNotEqual(data.md5(fallback), expected)

    def test_near_identical(self):
        """Float noise passes; another selection, another order or a larger difference is reported."""
        sub = self.valid()
        with tempfile.TemporaryDirectory() as tmp:
            ref = data.write_submission(sub, Path(tmp) / "ref.csv")

            def check(new_sub, **kw):
                return data.near_identical(data.write_submission(new_sub, Path(tmp) / "new.csv"), ref, **kw)

            noisy = sub.assign(priority=np.where(sub.priority > 0, sub.priority - 4e-6, 0.0))
            self.assertEqual(check(noisy), [])
            self.assertTrue(check(noisy, tol=1e-6))
            dropped = sub.copy()
            dropped.loc[1, "priority"] = 0.0
            self.assertTrue(any("selection" in p for p in check(dropped)))
            swapped = sub.copy()
            swapped.loc[[1, 2], "priority"] = swapped.loc[[2, 1], "priority"].to_numpy()
            self.assertTrue(any("order" in p for p in check(swapped, tol=10)))

    def test_write_is_platform_independent(self):
        """The written bytes do not depend on os.linesep: always CRLF, like the committed container CSVs."""
        sub = self.valid()
        with tempfile.TemporaryDirectory() as tmp:
            outs = {}
            for sep in ("\n", "\r\n"):
                with mock.patch("os.linesep", sep):
                    buf = io.BytesIO()
                    sub.to_csv(buf, index=False)  # pandas' default follows the patched os.linesep
                    self.assertEqual(buf.getvalue().count(b"\r") > 0, sep == "\r\n")
                    p1 = data.write_submission(sub, Path(tmp) / f"s{len(sep)}.csv")
                    p2, _ = data.write_container_csv(sub, Path(tmp) / f"c{len(sep)}.csv", Path(tmp) / "none.csv", "x")
                    outs[sep] = (p1.read_bytes(), p2.read_bytes())
            self.assertEqual(outs["\n"], outs["\r\n"])
            raw = outs["\n"][0]
            self.assertTrue(raw.startswith(b"id,priority\r\n") and raw.endswith(b"\r\n"))
            self.assertEqual(raw.count(b"\r\n"), raw.count(b"\n"))
            self.assertEqual(raw.count(b"\r\n"), len(sub) + 1)

    def test_reads_lf_and_crlf(self):
        """Submission CSVs and the dataset loaders give the same frames for LF and CRLF files."""
        sub = self.valid()
        with tempfile.TemporaryDirectory() as tmp:
            crlf = data.write_submission(sub, Path(tmp) / "crlf.csv")
            lf = Path(tmp) / "lf.csv"
            lf.write_bytes(crlf.read_bytes().replace(b"\r\n", b"\n"))
            a, b = pd.read_csv(crlf), pd.read_csv(lf)
            pd.testing.assert_frame_equal(a, b)
            data.validate_submission(a, distinct=False)
            data.validate_submission(b, distinct=False)
            copies = {}
            for name in ("TEST_CSV", "TEST_ENRICHED"):
                src = getattr(data, name)
                for kind, conv in (("crlf", lambda x: x.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")),
                                   ("lf", lambda x: x.replace(b"\r\n", b"\n"))):
                    dst = Path(tmp) / f"{kind}_{src.name}"
                    dst.write_bytes(conv(src.read_bytes()))
                    copies[name, kind] = dst
            frames = {}
            for kind in ("crlf", "lf"):
                with mock.patch.object(data, "TEST_CSV", copies["TEST_CSV", kind]), \
                        mock.patch.object(data, "TEST_ENRICHED", copies["TEST_ENRICHED", kind]):
                    frames[kind] = data.test_ids(), data.load_test()
            pd.testing.assert_series_equal(frames["crlf"][0], frames["lf"][0])
            te_crlf, te_lf = frames["crlf"][1], frames["lf"][1]
            self.assertEqual(te_crlf.shape, (data.N_TEST, te_lf.shape[1]))
            self.assertEqual(list(te_crlf.columns), list(te_lf.columns))
            self.assertTrue((te_crlf["id"].to_numpy() == te_lf["id"].to_numpy()).all())
            pd.testing.assert_frame_equal(te_crlf[data.RAW_COLUMNS], te_lf[data.RAW_COLUMNS])

    def test_container_output(self):
        model = Path("model_dir")
        self.assertEqual(data.container_output(model, "m.csv", "x/y.csv"), Path("x/y.csv"))
        with mock.patch.object(data, "ARTIFACTS_FROM_ENV", False):
            self.assertEqual(data.container_output(model, "m.csv"), model / "m.csv")
        with mock.patch.object(data, "ARTIFACTS_FROM_ENV", True):
            self.assertEqual(data.container_output(model, "m.csv"), data.CSV / "m.csv")
            self.assertEqual(data.container_output(model, "m.csv", "x/y.csv"), Path("x/y.csv"))


if __name__ == "__main__":
    unittest.main()
