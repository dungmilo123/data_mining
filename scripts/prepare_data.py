#!/usr/bin/env python3
"""Normalise the competition CSV files into clean, parseable CSVs.

`datasets/Test.csv` is not actually a CSV: it was saved from TextEdit as Rich
Text Format, so every row ends with an RTF line continuation (`\\` + newline)
behind an RTF header. This script strips that wrapper, validates the result and
writes `datasets/test_formatted.csv`.

Usage:
    uv run python scripts/prepare_data.py
    uv run python scripts/prepare_data.py --src datasets/Test.csv --out datasets/test_formatted.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from collections import Counter
from pathlib import Path

EXPECTED_HEADER = ["id", "title", "venue", "year", "authors", "doi"]
EXPECTED_ROWS = 596

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "datasets" / "Test.csv"
DEFAULT_OUT = ROOT / "datasets" / "test_formatted.csv"
TRAIN = ROOT / "datasets" / "train.csv"

_CONTROL_WORD = re.compile(r"\\([a-zA-Z]+)(-?\d+)?[ ]?")
_UNICODE_ESCAPE = re.compile(r"\\u(-?\d+)[ ]?\??")


def looks_like_rtf(raw: str) -> bool:
    return raw.lstrip().startswith("{\\rtf")


def rtf_unescape(text: str) -> str:
    """Convert an RTF body into plain text.

    Handles ``\\{``, ``\\}``, ``\\\\``, ``\\'hh`` (cp1252 bytes), ``\\uNNNN``,
    backslash-newline paragraph breaks, and drops other control words.
    """
    out: list[str] = []
    pending = bytearray()
    i, n = 0, len(text)

    def flush() -> None:
        if pending:
            out.append(pending.decode("cp1252", "replace"))
            pending.clear()

    while i < n:
        ch = text[i]

        if ch == "\\":
            nxt = text[i + 1] if i + 1 < n else ""

            if nxt == "'":  # \'hh -> single cp1252 byte
                pending.append(int(text[i + 2 : i + 4], 16))
                i += 4
                continue

            if nxt in "\\{}":  # escaped literal
                flush()
                out.append(nxt)
                i += 2
                continue

            if nxt in "\r\n":  # backslash + newline == paragraph break
                flush()
                out.append("\n")
                i += 2
                if nxt == "\r" and i < n and text[i] == "\n":
                    i += 1
                continue

            if nxt == "u":  # \uNNNN? (negative values are signed 16-bit)
                m = _UNICODE_ESCAPE.match(text, i)
                if m:
                    flush()
                    code = int(m.group(1))
                    if code < 0:
                        code += 65536
                    out.append(chr(code))
                    i = m.end()
                    continue

            m = _CONTROL_WORD.match(text, i)  # other control words: drop
            if m:
                flush()
                if m.group(1) in {"par", "line"}:
                    out.append("\n")
                elif m.group(1) == "tab":
                    out.append("\t")
                i = m.end()
                continue

            i += 1  # stray backslash
            continue

        if ch in "{}":
            i += 1
            continue

        flush()
        out.append(ch)
        i += 1

    flush()
    return "".join(out)


def extract_body(raw: str) -> str:
    """Return the CSV payload from a (possibly) RTF-wrapped file."""
    if not looks_like_rtf(raw):
        return raw

    # The payload starts at the header row; everything before it is RTF preamble.
    start = raw.find("id,title")
    if start == -1:
        raise ValueError("could not locate the 'id,title' header inside the RTF payload")

    body = rtf_unescape(raw[start:]).strip()
    # A trailing RTF group brace may survive the unescape.
    return body.rstrip("}").rstrip()


def parse_csv(text: str) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValueError("no header row found")
    header = [f.strip() for f in reader.fieldnames]
    rows = [row for row in reader if any((v or "").strip() for v in row.values())]
    return header, rows


def validate(rows: list[dict[str, str]], header: list[str]) -> list[str]:
    problems: list[str] = []

    if header != EXPECTED_HEADER:
        problems.append(f"header is {header}, expected {EXPECTED_HEADER}")

    if len(rows) != EXPECTED_ROWS:
        problems.append(f"{len(rows)} data rows, expected {EXPECTED_ROWS}")

    extra = Counter(len(r) for r in rows)
    if set(extra) != {len(EXPECTED_HEADER)}:
        problems.append(f"ragged rows: {dict(extra)}")

    ids = [r["id"] for r in rows]
    dupes = [i for i, c in Counter(ids).items() if c > 1]
    if dupes:
        problems.append(f"duplicate ids: {dupes[:10]}")

    bad_ids = [i for i in ids if not i.isdigit()]
    if bad_ids:
        problems.append(f"non-numeric ids: {bad_ids[:10]}")

    if not all((r.get("title") or "").strip() for r in rows):
        problems.append("some rows have an empty title")

    return problems


def describe(rows: list[dict[str, str]]) -> None:
    print(f"  rows            {len(rows)}")
    print(f"  unique ids      {len({r['id'] for r in rows})}")
    print(f"  id range        {min(int(r['id']) for r in rows)} .. {max(int(r['id']) for r in rows)}")

    for col in ("title", "venue", "year", "authors", "doi"):
        missing = sum(1 for r in rows if not (r.get(col) or "").strip())
        print(f"  missing {col:<8} {missing}")

    venues = Counter(r["venue"] for r in rows)
    print(f"  venues          {dict(venues.most_common())}")

    if TRAIN.exists():
        with TRAIN.open(newline="", encoding="utf-8") as fh:
            train_ids = {r["id"] for r in csv.DictReader(fh)}
        overlap = train_ids & {r["id"] for r in rows}
        status = "none" if not overlap else f"{len(overlap)} (LEAKAGE RISK: {sorted(overlap)[:5]})"
        print(f"  overlap w/ train {status}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC, help=f"input file (default: {DEFAULT_SRC.relative_to(ROOT)})")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output CSV (default: {DEFAULT_OUT.relative_to(ROOT)})")
    args = ap.parse_args()

    if not args.src.exists():
        print(f"error: input not found: {args.src}", file=sys.stderr)
        return 1

    raw = args.src.read_text(encoding="utf-8", errors="replace")
    print(f"reading {args.src.relative_to(ROOT)} ({'RTF-wrapped' if looks_like_rtf(raw) else 'plain CSV'})")

    try:
        header, rows = parse_csv(extract_body(raw))
    except (ValueError, csv.Error) as exc:
        print(f"error: could not parse payload: {exc}", file=sys.stderr)
        return 1

    problems = validate(rows, header)
    describe(rows)

    if problems:
        print("\nvalidation FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EXPECTED_HEADER, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (row.get(k) or "").strip() for k in EXPECTED_HEADER})

    print(f"\nwrote {args.out.relative_to(ROOT)} ({len(rows)} rows, {len(EXPECTED_HEADER)} columns)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
