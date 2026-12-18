"""Tests of rank-ft-3avg-bgel-spec2ad-order_ensemble (v3h). Run on their own:
    uv run --frozen python -m unittest discover -s _submited_container/rank-ft-3avg-bgel-spec2ad-order_ensemble/tests -v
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from reading_priority import data  # noqa: E402
from reading_priority.data import OOF, md5  # noqa: E402
from rank_ft3ko import blend, cli, spec2ad  # noqa: E402

CFG = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
# Documented blend (abstract.md, CLAUDE.md): v1 weights + three calibrated ranking fine-tunes at 2.5 / 3 each (v3c)
# + the calibrated bge-large ranking fine-tune (12 layers frozen) at 1 (v3d) + the calibrated SPECTER2 adapter
# kernel SVR (no bonus) at 2 = the order blend; the selection blend is v3d (the same weights without spec2ad).
DOCUMENTED_WEIGHTS = {"ridge": 1.0, "svr": 0.5, "knn": 0.5, "logit": 0.5,
                      "ft_rank": 2.5 / 3, "ft_rank_s100": 2.5 / 3, "ft_rank_bges": 2.5 / 3,
                      "ft_rank_bgel_f12": 1.0, "spec2ad_mean_b0": 2.0}
KERNEL = {"spec2ad_mean_b0": {"adapters": ["proximity", "regression"], "bonus": 0.0, "C": 3.0, "epsilon": 0.01}}
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
DOCUMENTED_RANK = {
    "ft_rank": {"model": MINILM, "seed_offset": 0, "boundary": 0.0, "text": "venue"},
    "ft_rank_s100": {"model": MINILM, "seed_offset": 100, "boundary": 0.0, "text": "venue"},
    "ft_rank_bges": {"model": "BAAI/bge-small-en-v1.5", "seed_offset": 0, "boundary": 0.0, "text": "venue"},
    "ft_rank_bgel_f12": {"model": "BAAI/bge-large-en-v1.5", "seed_offset": 0, "boundary": 0.0, "text": "venue",
                         "freeze": 12},
}
SHARED = ["y", "folds", "ids_train", "ids_test", "is_paper_train", "is_paper_test"]


def missing_cache():
    """Cache files the build reads; if any is missing the build would train, so the test is skipped."""
    need = [OOF / "meta.json"] + [OOF / f"{k}.npy" for k in SHARED]
    need += [OOF / f"{n}_{part}.npy" for n in CFG["order_weights"] if n not in CFG["kernel_components"]
             for part in ("oof", "test")]
    need += [data.ARTIFACTS / f"emb_specter2-{a}_title.npy" for s in CFG["kernel_components"].values()
             for a in s["adapters"]]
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
        self.assertIn("from rank_ft3ko.cli import main", (MODEL_DIR / "run.py").read_text(encoding="utf-8"))
        self.assertEqual(set(CFG["rank_components"]), set(DOCUMENTED_RANK))
        self.assertTrue(set(CFG["rank_components"]) <= set(CFG["weights"]))

    def test_documented_weights(self):
        self.assertEqual(set(CFG["order_weights"]), set(DOCUMENTED_WEIGHTS))
        for n, w in DOCUMENTED_WEIGHTS.items():
            self.assertAlmostEqual(CFG["order_weights"][n], w, places=15, msg=n)
        v3d = {n: w for n, w in DOCUMENTED_WEIGHTS.items() if n not in KERNEL}
        self.assertEqual(CFG["weights"], v3d)

    def test_select_order_priority(self):
        select = np.array([0.0, 3.0, 2.0, 5.0, 1.0])
        order = np.array([9.0, 1.0, 2.0, -1.0, 7.0])
        pri = blend.select_order_priority(select, order, cut=1.5)
        self.assertEqual(list(pri > 0), [False, True, True, True, False])  # selection from `select` only
        self.assertEqual(list(np.argsort(-pri)[:3]), [2, 1, 3])  # order from `order` only
        self.assertAlmostEqual(pri.max(), 10.0)

    def test_selected_count(self):
        # Same selection rule as v3d (no dependency on its folder: policy.md): 350 of 596 selected.
        self.assertEqual(int((pd.read_csv(MODEL_DIR / CFG["output"])["priority"] > 0).sum()), 350)
        self.assertEqual(CFG["rank_components"], DOCUMENTED_RANK)
        self.assertEqual({n: {k: v for k, v in s.items() if k != "embeddings"}
                          for n, s in CFG["kernel_components"].items()}, KERNEL)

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
        sub = pd.read_csv(MODEL_DIR / CFG["output"])
        self.assertEqual(list(sub.columns), ["id", "priority"])
        self.assertEqual(len(sub), 596)
        data.validate_submission(sub, distinct=True)

    def test_meta_mismatch_is_refused_before_any_fit(self):
        # A stored setting that differs from config.json stops the run before anything is fitted.
        from reading_priority import oof, rankloss

        def fake_mismatch(name, expected):
            return ([f"{name}_meta.json (stored, expected): {{'model': ('BAAI/bge-base-en-v1.5', "
                     "'BAAI/bge-large-en-v1.5')}"] if name == "ft_rank_bgel_f12" else [])

        with mock.patch.object(oof, "ensure") as base_fit, \
                mock.patch.object(rankloss, "meta_mismatch", side_effect=fake_mismatch), \
                mock.patch.object(rankloss, "ensure") as rank_fit, \
                self.assertRaises(SystemExit) as e:
            blend.load_components(CFG, test=False)
        self.assertIn("ft_rank_bgel_f12", str(e.exception.code))
        base_fit.assert_called_once()
        rank_fit.assert_not_called()


class KernelMemberTests(unittest.TestCase):
    def test_target_bonus(self):
        y = np.array([1, 2, 3, 5])
        np.testing.assert_allclose(spec2ad.target(y, 0.0), [0, 0.25, 0.5, 1])
        np.testing.assert_allclose(spec2ad.target(y, 0.5), [0, 0.75 / 1.5, 1 / 1.5, 1])

    def test_kernel_uses_train_rows_only(self):
        rng = np.random.default_rng(0)
        emb = {"p": rng.normal(size=(30, 8)), "r": rng.normal(size=(30, 8))}
        a, b = np.arange(20), np.arange(20, 30)
        ka, kb = spec2ad.kernels(emb, a, b)
        self.assertEqual((ka.shape, kb.shape), ((20, 20), (10, 20)))
        np.testing.assert_allclose(np.diag(ka), 1.0)
        emb2 = {k: np.vstack([v[:20], 100 * v[20:]]) for k, v in emb.items()}  # change only the new rows
        np.testing.assert_array_equal(spec2ad.kernels(emb2, a, b)[0], ka)

    def test_missing_embeddings_stop_with_command(self):
        with mock.patch.object(spec2ad, "ARTIFACTS", Path(tempfile.gettempdir()) / "no_such_dm_dir"), \
                self.assertRaises(SystemExit) as e:
            spec2ad.load_embeddings(["proximity"])
        self.assertIn("embed_specter2_adapters.py", str(e.exception.code))


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        gone = missing_cache()
        if gone:
            self.skipTest(f"artifacts cache incomplete ({len(gone)} files missing, e.g. {gone[0]}); "
                          "build it with the commands in README.md")

    def test_stored_settings_match_config(self):
        from reading_priority import rankloss
        for n, expected in CFG["rank_components"].items():
            self.assertEqual(rankloss.meta_mismatch(n, expected), [], n)
        # The freeze setting is checked: the stored bge-large run (freeze 12) does not pass as unfrozen.
        unfrozen = {k: v for k, v in CFG["rank_components"]["ft_rank_bgel_f12"].items() if k != "freeze"}
        self.assertNotEqual(rankloss.meta_mismatch("ft_rank_bgel_f12", unfrozen), [])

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
