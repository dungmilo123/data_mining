"""Tests of mse-ft-minilm_ensemble (v2). Run on their own:
    uv run --frozen python -m unittest discover -s _submited_container/mse-ft-minilm_ensemble/tests -v
(also collected by the root suite through tests/test_containers.py). Nothing is trained: the
reproduction test runs only when the artifacts/oof/ cache is complete and is skipped otherwise; it
checks the exact md5 with the recorded artifacts/ cache, else (DM_ARTIFACTS) float-noise tolerance."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

MODEL_DIR = Path(__file__).resolve().parents[1]
for _p in (MODEL_DIR.parents[1] / "src", MODEL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402

from reading_priority import data  # noqa: E402
from reading_priority.data import OOF, md5  # noqa: E402
from mse_ft import blend, cli  # noqa: E402

CFG = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
# Documented blend (abstract.md, CLAUDE.md): v1 weights + the MSE fine-tune at 2.5.
DOCUMENTED_WEIGHTS = {"ridge": 1.0, "svr": 0.5, "knn": 0.5, "logit": 0.5, "ft": 2.5}
SHARED = ["y", "folds", "ids_train", "ids_test", "is_paper_train", "is_paper_test"]


def missing_cache():
    """Cache files the build reads; if any is missing the build would train, so the test is skipped."""
    need = [OOF / "meta.json"] + [OOF / f"{k}.npy" for k in SHARED]
    need += [OOF / f"{n}_{part}.npy" for n in CFG["components"] for part in ("oof", "test")]
    return [str(p) for p in need if not p.exists()]


class ConfigTests(unittest.TestCase):
    def test_config_is_what_run_py_uses(self):
        self.assertEqual(blend.load_config(MODEL_DIR), CFG)
        self.assertEqual(CFG["method"], MODEL_DIR.name)
        self.assertEqual(CFG["output"], f"{MODEL_DIR.name}.csv")
        with mock.patch.object(data, "ARTIFACTS_FROM_ENV", False):  # default: the committed file
            self.assertEqual(blend.output_path(MODEL_DIR, CFG), MODEL_DIR / CFG["output"])
        with mock.patch.object(data, "ARTIFACTS_FROM_ENV", True):  # DM_ARTIFACTS set: <DM_ARTIFACTS>/csv/
            self.assertEqual(blend.output_path(MODEL_DIR, CFG), data.CSV / CFG["output"])
        self.assertEqual(blend.output_path(MODEL_DIR, CFG, "x/y.csv"), Path("x/y.csv"))  # --out
        self.assertIn("from mse_ft.cli import main", (MODEL_DIR / "run.py").read_text(encoding="utf-8"))
        self.assertEqual(list(CFG["components"]), list(CFG["weights"]))
        self.assertNotEqual(CFG["expected_md5"], CFG["legacy_md5"])  # see legacy_note in config.json

    def test_documented_weights(self):
        from reading_priority import oof  # the v2 reference blend in artifacts/oof/meta.json
        self.assertEqual(CFG["weights"], DOCUMENTED_WEIGHTS)
        self.assertEqual(CFG["weights"], oof.V2_WEIGHTS)

    def test_cli_help(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as e:
            cli.main(["--help"], MODEL_DIR)
        self.assertEqual(e.exception.code, 0)
        self.assertIn("--out", out.getvalue())

    def test_committed_csv_md5(self):
        self.assertEqual(md5(MODEL_DIR / CFG["output"]), CFG["expected_md5"])

    def test_committed_csv_is_valid(self):
        # No cache needed: the committed CSV meets the submission contract the build enforces
        # (positive priorities distinct, the strictest check).
        data.validate_submission(pd.read_csv(MODEL_DIR / CFG["output"]), distinct=True)

    def test_force_only_for_train(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
            cli.main(["--force"], MODEL_DIR)  # build never overwrites the committed CSV
        self.assertEqual(e.exception.code, 2)

    def test_committed_csv_is_not_overwritten(self):
        sub = pd.read_csv(MODEL_DIR / CFG["output"])
        sub["priority"] = sub["priority"] / 2  # another md5
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / CFG["output"]).write_bytes((MODEL_DIR / CFG["output"]).read_bytes())
            with mock.patch.object(data, "ARTIFACTS_FROM_ENV", False), self.assertRaises(SystemExit):
                blend.write_csv(model, CFG, sub)
            self.assertEqual(md5(model / CFG["output"]), CFG["expected_md5"])
            with mock.patch.object(data, "ARTIFACTS_FROM_ENV", False), \
                    contextlib.redirect_stdout(io.StringIO()):
                _, digest = blend.write_csv(model, CFG, sub, force=True)
            self.assertEqual(md5(model / CFG["output"]), digest)


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        gone = missing_cache()
        if gone:
            self.skipTest(f"artifacts cache incomplete ({len(gone)} files missing, e.g. {gone[0]}); "
                          "build it with the commands in README.md")

    def test_build_reproduces_expected_md5(self):
        """Exact md5 with the recorded artifacts/ cache, float-noise tolerance with any other.

        Recorded artifacts/ cache: the exact expected_md5. Any other cache (DM_ARTIFACTS, e.g. a
        from-scratch run): same selection and order as the committed CSV, priorities within 1e-5."""
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = blend.build(MODEL_DIR, out=Path(tmp) / "sub.csv")
            if data.RECORDED_CACHE:
                mode = "exact md5 (recorded artifacts/ cache)"
                sys.stderr.write(f"[mode: {mode}] ")
                self.assertEqual(md5(out), CFG["expected_md5"], f"mode: {mode}; a cache rebuilt from scratch "
                                 "matches only up to float noise: run it with DM_ARTIFACTS=<dir> (tolerance mode)")
            else:
                mode = f"tolerance (cache {data.ARTIFACTS} is not the recorded artifacts/)"
                sys.stderr.write(f"[mode: {mode}] ")
                self.assertEqual(data.near_identical(out, MODEL_DIR / CFG["output"], tol=1e-5), [], f"mode: {mode}")


if __name__ == "__main__":
    unittest.main()
