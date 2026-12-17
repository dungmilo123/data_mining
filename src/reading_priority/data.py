"""Project paths, dataset loaders and the submission contract.

datasets/ holds the competition inputs unchanged (read-only); artifacts/ holds every cache and
generated file (embeddings, artifacts/oof/ predictions, experiment outputs).

Environment: DM_ARTIFACTS=<dir> replaces ROOT/artifacts as the cache root (e.g. a clean re-run into
an empty folder); it is read once, at import time. Every artifacts path of the project derives from
ARTIFACTS below. With DM_ARTIFACTS set, a container's run.py also writes its CSV to ARTIFACTS/csv/
instead of its committed <method>.csv (container_output).
"""
import hashlib
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
ARTIFACTS_FROM_ENV = bool(os.environ.get("DM_ARTIFACTS"))
ARTIFACTS = Path(os.environ.get("DM_ARTIFACTS") or ROOT / "artifacts").resolve()
OOF = ARTIFACTS / "oof"  # per-model out-of-fold and test predictions (reading_priority.oof)
EXPERIMENTS = ARTIFACTS / "experiments"  # outputs of experiments/*.py
CSV = ARTIFACTS / "csv"  # container CSVs of a DM_ARTIFACTS run (container_output)
CONTAINERS = ROOT / "_submited_container"
# True when the cache is the recorded ROOT/artifacts/ that the containers' expected_md5 were built from.
# Any other cache (DM_ARTIFACTS, e.g. a from-scratch run) reproduces the CSVs only up to float noise
# (near_identical), so the container tests then compare selection, order and priorities instead.
RECORDED_CACHE = ARTIFACTS == (ROOT / "artifacts").resolve()

TRAIN_CSV = DATASETS / "train.csv"
TEST_CSV = DATASETS / "test.csv"
TRAIN_ENRICHED = DATASETS / "train_enriched_reviewed_v3.csv"
TEST_ENRICHED = DATASETS / "test_enriched_reviewed_v3.csv"

N_TRAIN, N_TEST = 2494, 596
RAW_COLUMNS = ["id", "title", "venue", "year", "authors", "doi"]
LABEL = "Label"
# SHA-256 of the files as received (checked by scripts/prepare_data.py --check).
SHA256 = {
    "train.csv": "d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a",
    "test.csv": "d114e625fc0003c717d421bb4b2c90097fe2b4b141319394b8bacb6553edc032",
    "train_enriched_reviewed_v3.csv": "1aad0851cfb1a57f2f6f900ae5e7e6a4c8626e0bbd3b035639f534d5bc83a9f4",
    "test_enriched_reviewed_v3.csv": "cd43dbeacf0947976dd09737675ef530fedce0bfdb8475d40d5880805980bf24",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_train(**kw):
    """Enriched train frame (raw columns + Label + metadata), train-row order."""
    return pd.read_csv(TRAIN_ENRICHED, **kw)


def load_test(**kw):
    """Enriched test frame, same ids and order as datasets/test.csv."""
    return pd.read_csv(TEST_ENRICHED, **kw)


def load_frames():
    """Train and test frames in a shared row space; column 'row' indexes the embedding matrices
    (train rows first, then test rows)."""
    tr, te = load_train(), load_test()
    tr["row"] = np.arange(len(tr))
    te["row"] = np.arange(len(te)) + len(tr)
    return tr, te


# Line terminator of every written submission CSV. The committed container CSVs (and their expected_md5)
# have CRLF line endings, so it is fixed here instead of DataFrame.to_csv's default os.linesep: the same
# bytes, and the same md5, on Windows, Linux and Colab. Reading accepts LF and CRLF alike (pd.read_csv).
LINE_TERMINATOR = "\r\n"


def submission_bytes(sub):
    """The exact bytes written for `sub`: header id,priority, no index, CRLF line endings, platform
    independent."""
    buf = io.BytesIO()
    sub.to_csv(buf, index=False, lineterminator=LINE_TERMINATOR)
    return buf.getvalue()


def test_ids():
    """The ids of datasets/test.csv in file order (pandas Series)."""
    return pd.read_csv(TEST_CSV)["id"]


def validate_submission(sub, distinct=False):
    """Assert the Kaggle submission invariants: columns exactly id,priority; one row per test id, in
    datasets/test.csv order; priorities finite and in [0, 10]. distinct=True also requires all
    positive priorities to be distinct (so the metric's tie-breaking never matters)."""
    ids = test_ids()
    assert list(sub.columns) == ["id", "priority"], list(sub.columns)
    assert len(sub) == len(ids) == N_TEST and sub["id"].is_unique and set(sub["id"]) == set(ids)
    assert (sub["id"].to_numpy() == ids.to_numpy()).all(), "ids not in test.csv order"
    pri = sub["priority"].to_numpy(dtype=float)
    assert np.isfinite(pri).all() and (pri >= 0).all() and (pri <= 10).all()
    if distinct:
        pos = pri[pri > 0]
        assert len(np.unique(pos)) == len(pos), "positive priorities are not distinct"


def write_submission(sub, path, distinct=False):
    """Validate `sub` and write it as CSV (header id,priority, no index, CRLF: submission_bytes)."""
    validate_submission(sub, distinct=distinct)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(submission_bytes(sub))
    return path


def near_identical(new, ref, tol=1e-5):
    """Differences of the submission CSV `new` from `ref` beyond float noise, as a list of strings (empty if
    none): both must have the same ids in the same rows, the same selected ids (priority > 0), the same
    metric order of the selection (priority descending, ties by id as text) and max abs priority diff
    <= tol. Used by the container tests with a cache other than the recorded one (RECORDED_CACHE)."""
    a, b = pd.read_csv(new), pd.read_csv(ref)
    if list(a.columns) != ["id", "priority"] or list(b.columns) != ["id", "priority"]:
        return [f"columns {list(a.columns)} vs {list(b.columns)}"]
    if len(a) != len(b) or (a["id"].to_numpy() != b["id"].to_numpy()).any():
        return ["the ids differ or are in another row order"]
    pa, pb = a["priority"].to_numpy(dtype=float), b["priority"].to_numpy(dtype=float)
    problems = []
    sa, sb = pa > 0, pb > 0
    if (sa != sb).any():
        problems.append(f"selection differs: {int((sa & ~sb).sum())} only in {Path(new).name}, "
                        f"{int((sb & ~sa).sum())} only in {Path(ref).name}")
    else:
        ids = a["id"].astype(str).to_numpy()
        order = lambda p: [ids[i] for i in sorted(np.flatnonzero(sa), key=lambda i: (-p[i], ids[i]))]  # noqa: E731
        if order(pa) != order(pb):
            problems.append("the selected ids are in a different order")
    diff = float(np.abs(pa - pb).max())
    if diff > tol:
        problems.append(f"max abs priority diff {diff:.3g} > {tol:g}")
    return problems


def container_output(model_dir, filename, out=None):
    """Where a container's run.py writes its CSV: `out` if given (--out PATH); else ARTIFACTS/csv/<filename>
    when DM_ARTIFACTS is set (a re-run into another cache never touches the committed file); else the
    committed model_dir/<filename>."""
    if out is not None:
        return Path(out)
    return (CSV if ARTIFACTS_FROM_ENV else Path(model_dir)) / filename


def _guards_committed(path, committed):
    """True if writing to `path` would replace the existing committed container CSV."""
    path, committed = Path(path), Path(committed)
    return committed.exists() and path.resolve() == committed.resolve()


def guard_notice(path, committed, expected_md5, force=False, fallback=None):
    """One line for the start of a long fit (run.py train/fit): what write_container_csv will do with the
    committed CSV at the end. None if `path` is not the committed file (--out, DM_ARTIFACTS)."""
    if not _guards_committed(path, committed):
        return None
    if force:
        return (f"NOTE: --force: the result will overwrite the committed {committed} even if its md5 differs "
                f"from expected_md5 {expected_md5}.")
    where = f"written to {fallback} instead" if fallback is not None else "not written"
    return (f"NOTE: the result replaces the committed {committed} only if its md5 equals expected_md5 "
            f"{expected_md5}; otherwise it is refused, {where}, and the run exits with code 1.")


def write_container_csv(sub, path, committed, expected_md5, distinct=True, force=False, fallback=None):
    """Validate `sub` and write it to `path`; returns (path, md5 of the written bytes).

    The committed container CSV is append-only (policy.md): if `path` is the existing `committed` file
    and the new md5 differs from `expected_md5`, the committed file is not touched and the run exits with
    an error (SystemExit, exit code 1). With `fallback` (a path; run.py train/fit pass
    ARTIFACTS/csv/<output> so a long fit is not lost) the refused CSV is written there first; without it
    nothing is written. force=True (an intentional regeneration, run.py train/fit --force) overwrites the
    committed file instead and prints the md5 change. The bytes are those of submission_bytes (same as
    write_submission)."""
    validate_submission(sub, distinct=distinct)
    data = submission_bytes(sub)
    digest = hashlib.md5(data).hexdigest()
    path, committed = Path(path), Path(committed)
    if _guards_committed(path, committed) and digest != expected_md5:
        old = md5(committed)
        if not force:
            if fallback is not None:
                fallback = Path(fallback)
                fallback.parent.mkdir(parents=True, exist_ok=True)
                fallback.write_bytes(data)
                saved = f"The result was written to {fallback} instead."
                print(f"REFUSED: md5 {digest} != expected_md5 {expected_md5}: the committed {committed} is "
                      f"unchanged; the new CSV was written to {fallback}.", flush=True)
            else:
                saved = "Nothing was written."
            sys.exit(f"ERROR: refusing to overwrite the committed {committed}: the new CSV has md5 {digest}, "
                     f"expected_md5 is {expected_md5} (file on disk: {old}). {saved} Write the "
                     "result elsewhere with --out PATH (or set DM_ARTIFACTS: it goes to <DM_ARTIFACTS>/csv/), "
                     "or put a changed model into a new _submited_container/ folder (policy.md: containers are "
                     "append-only). Use --force (train/fit) only to regenerate the committed file on purpose.")
        print(f"WARNING: --force: overwriting the committed {committed}: md5 {old} -> {digest} "
              f"(expected_md5 {expected_md5})", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path, digest
