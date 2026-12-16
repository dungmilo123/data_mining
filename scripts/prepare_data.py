"""Verify the competition inputs in datasets/ (read-only; nothing is converted or written).

Our test.csv is already a clean CSV (no RTF wrapper), so there is nothing to prepare: with or without
--check the script only validates the files and prints their SHA-256.

Checks: the four files exist and their SHA-256 matches reading_priority.data.SHA256; raw columns
exactly id,title,venue,year,authors,doi (+ Label for train); 2,494 train / 596 test rows; unique ids;
train and test ids disjoint; labels are integers 1-5; the enriched files have the same ids in the
same order as the raw files plus the metadata columns the code uses.

Usage:  uv run --frozen python scripts/prepare_data.py --check      (exit code 1 on any failed check)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd  # noqa: E402

from reading_priority.data import (DATASETS, LABEL, N_TEST, N_TRAIN, RAW_COLUMNS, SHA256,  # noqa: E402
                                   TEST_CSV, TEST_ENRICHED, TRAIN_CSV, TRAIN_ENRICHED, sha256)

# Enriched columns read by src/reading_priority (baseline one-hot, fine-tune text variants, embeddings).
ENRICHED_USED = ["is_paper", "record_type", "paper_type", "publication_status", "venue_full_name", "abstract"]


def check():
    problems = []

    def need(ok, msg):
        if not ok:
            problems.append(msg)
        return ok

    for name, digest in SHA256.items():
        f = DATASETS / name
        if not need(f.exists(), f"{f} missing"):
            continue
        got = sha256(f)
        need(got == digest, f"{name}: sha256 {got} != expected {digest}")
        print(f"{name:<32} sha256 {got}  {'OK' if got == digest else 'MISMATCH'}")
    if problems:
        return problems

    need(not TEST_CSV.read_bytes().lstrip().startswith(b"{\\rtf"), "test.csv is RTF-wrapped")
    raw = {"train": pd.read_csv(TRAIN_CSV, dtype=str, keep_default_na=False),
           "test": pd.read_csv(TEST_CSV, dtype=str, keep_default_na=False)}
    enr = {"train": pd.read_csv(TRAIN_ENRICHED), "test": pd.read_csv(TEST_ENRICHED)}
    for part, n, cols in (("train", N_TRAIN, RAW_COLUMNS + [LABEL]), ("test", N_TEST, RAW_COLUMNS)):
        df, e = raw[part], enr[part]
        need(list(df.columns) == cols, f"{part}.csv columns {list(df.columns)} != {cols}")
        need(len(df) == n, f"{part}.csv: {len(df)} rows, expected {n}")
        need(df["id"].is_unique and (df["id"].str.strip() != "").all(), f"{part}.csv: ids not unique / empty")
        need(len(e) == n, f"{part} enriched: {len(e)} rows, expected {n}")
        need((e["id"].astype(str).to_numpy() == df["id"].to_numpy()).all(),
             f"{part} enriched: ids differ from {part}.csv (or another order)")
        missing = [c for c in cols + ENRICHED_USED if c not in e.columns]
        need(not missing, f"{part} enriched: missing columns {missing}")
        print(f"{part:<5}: {len(df)} rows, raw columns {','.join(df.columns)}; enriched {e.shape[1]} columns")
    lab = raw["train"][LABEL]
    if need(lab.str.fullmatch(r"[1-5]").all(), "train.csv: Label not an integer 1-5"):
        counts = lab.astype(int).value_counts().sort_index().to_dict()
        print(f"labels: {counts}  (rating > 1: {(lab.astype(int) > 1).mean():.1%})")
        need((enr["train"][LABEL].to_numpy() == lab.astype(int).to_numpy()).all(),
             "train enriched: Label differs from train.csv")
    need(not set(raw["train"]["id"]) & set(raw["test"]["id"]), "train and test ids overlap")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="validate datasets/ (also the default action)")
    ap.parse_args()
    problems = check()
    if problems:
        print("FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("datasets/ OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
