"""Cache bookkeeping of reading_priority.oof and reading_priority.rankloss (no model is trained)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from reading_priority import crossfit, finetune, oof, rankloss


class OofMetaTests(unittest.TestCase):
    def test_meta_lists_only_built_components(self):
        """build(["base"]) must not list ft in meta.json, so load_cache() with defaults works."""
        n_tr, n_te = 20, 6
        tr = pd.DataFrame({"id": np.arange(n_tr), "is_paper": True})
        te = pd.DataFrame({"id": np.arange(100, 100 + n_te), "is_paper": True})
        y = np.arange(n_tr) % 5 + 1
        folds = [(np.where(np.arange(n_tr) % 5 != k)[0], np.where(np.arange(n_tr) % 5 == k)[0]) for k in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            parts = out / "parts"
            parts.mkdir()
            for k in oof.FITS:  # finished per-fit results, so build() starts no job
                n = n_te if k == -1 else len(folds[k][1])
                np.savez(parts / f"base_{k}.npz", **{m: np.full(n, 2.0) for m in oof.GROUPS["base"]})
            with mock.patch.object(oof, "OUT", out), mock.patch.object(oof, "PARTS", parts), \
                    mock.patch.object(oof, "_data", lambda: (tr, te, None, y, folds)), \
                    mock.patch.object(oof, "run_parallel", side_effect=AssertionError("no fit expected")):
                oof.build(["base"])
                self.assertEqual(json.loads((out / "meta.json").read_text())["components"], oof.GROUPS["base"])
                self.assertEqual(oof.missing(["ridge", "ft"]), ["ft"])
            c = crossfit.load_cache(out)
            self.assertEqual(sorted(c["oof"]), sorted(oof.GROUPS["base"]))


class RankLossStateTests(unittest.TestCase):
    def assertDefaults(self):
        self.assertIs(finetune._texts, rankloss._DEFAULT_TEXTS)
        self.assertIs(finetune._Reg, rankloss._DEFAULT_REG)
        self.assertEqual(rankloss._FrozenReg.FREEZE, 0)
        self.assertEqual(rankloss.pairwise_loss.boundary, 0.0)

    def test_main_restores_finetune_patches(self):
        def fake_run(args):  # what _run does for --text full --freeze 3 --boundary 2, then fails
            finetune._texts, finetune._Reg = rankloss._texts_full, rankloss._FrozenReg
            rankloss._FrozenReg.FREEZE, rankloss.pairwise_loss.boundary = 3, 2.0
            raise SystemExit("stop")

        with mock.patch.object(rankloss, "_run", fake_run):
            with self.assertRaises(SystemExit):
                rankloss.main(["--text", "full", "--freeze", "3", "--boundary", "2"])
        self.assertDefaults()

    def test_main_restores_entry_state_and_threads(self):
        import torch
        threads = torch.get_num_threads()
        new = 1 if threads != 1 else 2

        def fake_run(args):
            torch.set_num_threads(new)
            finetune._texts = rankloss._texts_full
            raise SystemExit("stop")

        marker = object()
        old_texts = finetune._texts
        try:
            finetune._texts = marker  # a caller's own patch, active on entry: restored as found, not to the default
            with mock.patch.object(rankloss, "_run", fake_run):
                with self.assertRaises(SystemExit):
                    rankloss.main([])
            self.assertIs(finetune._texts, marker)
            self.assertEqual(torch.get_num_threads(), threads)
        finally:
            finetune._texts = old_texts
            torch.set_num_threads(threads)

    def test_real_run_patch_is_undone_on_early_exit(self):
        # --text full installs _texts_full before the --freeze check exits: nothing trains.
        with self.assertRaises(SystemExit):
            rankloss.main(["--text", "full", "--freeze", "-1"])
        self.assertDefaults()


class RankLossSettingsTests(unittest.TestCase):
    BASE = {"model": "sentence-transformers/all-MiniLM-L6-v2", "seed_offset": 0, "boundary": 0.0, "text": "venue"}

    def test_freeze_is_a_setting_key(self):
        self.assertIn("freeze", rankloss.SETTING_KEYS)

    def test_argv_for_uses_setting_keys(self):
        argv = rankloss.argv_for("ft_rank", self.BASE)
        self.assertEqual(argv, ["--model", self.BASE["model"], "--seed-offset", "0", "--boundary", "0.0",
                                "--text", "venue"])
        args = rankloss.parse_args(argv)
        self.assertEqual({k: getattr(args, k) for k in self.BASE}, self.BASE)
        with self.assertRaises(ValueError):
            rankloss.argv_for("ft_rank", {**self.BASE, "lr": 1e-5})  # not a setting key
        with self.assertRaises(ValueError):
            rankloss.meta_mismatch("ft_rank", {**self.BASE, "lr": 1e-5})

    def test_argv_for_freeze(self):
        self.assertNotIn("--freeze", rankloss.argv_for("ft_rank", self.BASE))
        self.assertNotIn("--freeze", rankloss.argv_for("ft_rank", {**self.BASE, "freeze": 0}))
        argv = rankloss.argv_for("ft_rank_x", {**self.BASE, "freeze": 8})
        self.assertEqual(argv[:2], ["--tag", "x"])
        self.assertEqual(argv[argv.index("--freeze") + 1], "8")
        self.assertEqual(rankloss.parse_args(argv).freeze, 8)

    def test_meta_mismatch_catches_freeze(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rankloss, "OUT", Path(tmp)):
            stored = {"name": "ft_rank_x", **self.BASE, "loss": "pairwise"}
            (Path(tmp) / "ft_rank_x_meta.json").write_text(json.dumps({**stored, "freeze": 8}))
            self.assertTrue(rankloss.meta_mismatch("ft_rank_x", self.BASE))  # stored 8, expected 0
            self.assertEqual(rankloss.meta_mismatch("ft_rank_x", {**self.BASE, "freeze": 8}), [])
            (Path(tmp) / "ft_rank_x_meta.json").write_text(json.dumps(stored))  # old meta: no freeze key
            self.assertEqual(rankloss.meta_mismatch("ft_rank_x", self.BASE), [])
            self.assertEqual(rankloss.meta_mismatch("ft_rank_x", {**self.BASE, "freeze": 0}), [])
            self.assertTrue(rankloss.meta_mismatch("ft_rank_x", {**self.BASE, "freeze": 2}))

    def test_settings_omit_freeze_zero(self):
        cfg = rankloss.settings(rankloss.parse_args([]), "ft_rank")
        self.assertNotIn("freeze", cfg)
        self.assertEqual(rankloss.settings(rankloss.parse_args(["--freeze", "4"]), "ft_rank")["freeze"], 4)


if __name__ == "__main__":
    unittest.main()
