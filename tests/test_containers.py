"""Collect every container's own tests (_submited_container/*/tests/test_*.py) into the root suite.

The container folders are not Python packages (their names contain '-'), so each tests/ folder is
discovered as its own top-level directory; the test modules and model packages have unique names
(test_title_emb / title_emb, test_mse_ft / mse_ft, test_rank_ft / rank_ft, test_rank_ft3 / rank_ft3,
test_rank_ft3l / rank_ft3l, test_rank_ft3s / rank_ft3s), so they can share one process.
"""
import unittest
from pathlib import Path

CONTAINERS = Path(__file__).resolve().parents[1] / "_submited_container"


def load_tests(loader, standard_tests, pattern):
    for tests_dir in sorted(CONTAINERS.glob("*/tests")):
        # A fresh loader per folder: discover() keeps per-call state (top-level dir).
        standard_tests.addTests(unittest.TestLoader().discover(str(tests_dir), pattern="test*.py",
                                                               top_level_dir=str(tests_dir)))
    return standard_tests
