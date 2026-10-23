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
import os
import tempfile
from pathlib import Path

EXPECTED_HEADER = ["id", "title", "venue", "year", "authors", "doi"]
EXPECTED_ROWS = 596

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reading_priority.data import load_papers, load_template, check_identities, parse_papers
DEFAULT_SRC = ROOT / "datasets" / "Test.csv"
DEFAULT_OUT = ROOT / "datasets" / "test_formatted.csv"
TRAIN = ROOT / "datasets" / "train.csv"

_CONTROL_WORD = re.compile(r"\\([a-zA-Z]+)(-?\d+)?[ ]?")
_UNICODE_ESCAPE = re.compile(r"\\u(-?\d+)[ ]?")


def looks_like_rtf(raw: str) -> bool:
    return raw.lstrip().startswith("{\\rtf")


def rtf_unescape(text: str) -> str:
    """Convert an RTF body into plain text.

    Handles ``\\{``, ``\\}``, ``\\\\``, ``\\'hh`` (cp1252 bytes), ``\\uNNNN``,
    backslash-newline paragraph breaks, and formatting control words. Unicode
    fallback counts 0/1 are supported; other counts fail explicitly.
    """
    out: list[str] = []
    pending = bytearray()
    i, n = 0, len(text)
    unicode_fallback_count = 1

    def flush() -> None:
        if pending:
            out.append(pending.decode("cp1252", "strict"))
            pending.clear()

    while i < n:
        ch = text[i]

        if ch == "\\":
            nxt = text[i + 1] if i + 1 < n else ""

            if not nxt:
                raise ValueError("trailing RTF backslash")
            if nxt == "'":  # \'hh -> single cp1252 byte
                token = text[i + 2 : i + 4]
                if not re.fullmatch(r"[0-9a-fA-F]{2}", token):
                    raise ValueError("malformed RTF hex escape")
                pending.append(int(token, 16))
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
                    if not -32768 <= code <= 65535:
                        raise ValueError("RTF unicode value out of range")
                    if code < 0:
                        code += 65536
                    out.append(chr(code))
                    i = m.end()
                    for _ in range(unicode_fallback_count):
                        if i >= n or text[i] in '{}\r\n':
                            raise ValueError('missing RTF Unicode fallback character')
                        if text[i] == "\\":
                            if text[i+1:i+2] == "'" and re.fullmatch(r'[0-9a-fA-F]{2}', text[i+2:i+4]):
                                i += 4
                            elif text[i+1:i+2] in ('{', '}', "\\"):
                                i += 2
                            else:
                                raise ValueError('unsupported RTF Unicode fallback escape')
                        else:
                            i += 1
                    continue

            m = _CONTROL_WORD.match(text, i)  # other control words: drop
            if m:
                flush()
                if m.group(1) == 'uc':
                    if m.group(2) not in ('0', '1'):
                        raise ValueError('unsupported RTF Unicode fallback count')
                    unicode_fallback_count = int(m.group(2))
                elif m.group(1) == 'u':
                    raise ValueError('malformed RTF Unicode escape')
                elif m.group(1) in {"par", "line"}:
                    out.append("\n")
                elif m.group(1) == "tab":
                    out.append("\t")
                i = m.end()
                continue

            raise ValueError(f"unsupported RTF control symbol: {nxt!r}")

        if ch == "{":
            raise ValueError('unsupported RTF subgroup inside CSV payload')
        if ch == "}":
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

    # Validate balanced groups, skipping escaped literals/hex sequences.
    depth, i = 0, 0
    while i < len(raw):
        if raw[i] == "\\":
            if i + 1 == len(raw):
                raise ValueError("trailing RTF backslash")
            i += 4 if raw[i+1] == "'" else 2
            continue
        if raw[i] == "{":
            depth += 1
        elif raw[i] == "}":
            depth -= 1
            if depth < 0 or (depth == 0 and raw[i+1:].strip()):
                raise ValueError("malformed RTF groups")
        i += 1
    if depth:
        raise ValueError("unbalanced RTF groups")
    start = raw.find("id,title")
    if start == -1:
        raise ValueError("could not locate the 'id,title' header inside the RTF payload")
    body = rtf_unescape(raw[start:]).strip()
    # Recombine UTF-16 surrogate pairs; reject lone surrogates.
    return body.encode('utf-16', 'surrogatepass').decode('utf-16')


def parse_csv(text: str):
    """Use the shared strict loader; expose compatible header/row records."""
    from dataclasses import asdict
    dataset = parse_papers(text, source='decoded test')
    return EXPECTED_HEADER, [{k: str(v) for k, v in asdict(p).items()} for p in dataset.papers]


def validate(rows, header):
    problems = []
    if header != EXPECTED_HEADER:
        problems.append(f'header is {header}, expected {EXPECTED_HEADER}')
    if len(rows) != EXPECTED_ROWS:
        problems.append(f'{len(rows)} data rows, expected {EXPECTED_ROWS}')
    return problems


def protected_output(out, src):
    protected = (src, TRAIN, DEFAULT_SRC, ROOT / 'datasets' / 'Submission.csv')
    for path in protected:
        if out.resolve() == path.resolve() or (out.exists() and path.exists() and out.samefile(path)):
            raise ValueError(f'protected source destination: {out}')


def prepare(src, out, check=False):
    """Validate before writing; check compares typed fields without writing.

    Supports the supplied TextEdit export and tested escape forms, rather than
    arbitrary RTF documents. Malformed/unsupported escapes fail explicitly.
    Raw/train/template paths and symlink/hardlink aliases are protected.
    """
    protected_output(out, src)
    raw = src.read_text(encoding='utf-8')
    header, rows = parse_csv(extract_body(raw))
    problems = validate(rows, header)
    if problems:
        raise ValueError('; '.join(problems))
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=EXPECTED_HEADER, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    payload = text.getvalue()
    decoded = parse_papers(payload, source=str(src))
    check_identities(load_papers(TRAIN, True), decoded,
                     load_template(ROOT / 'datasets' / 'Submission.csv'))
    if check:
        existing = load_papers(out)
        if existing != decoded:
            raise ValueError(f'decoded records differ from {out}')
        return len(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                         dir=out.parent, delete=False) as fh:
            temp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if load_papers(temp_path) != decoded:
            raise ValueError('temporary output validation failed')
        protected_output(out, src)
        os.replace(temp_path, out)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', type=Path, default=DEFAULT_SRC)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--check', action='store_true', help='read-only comparison to --out')
    args = ap.parse_args(argv)
    try:
        count = prepare(args.src, args.out, args.check)
    except (ValueError, OSError, UnicodeError, csv.Error) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    print(f'{"verified" if args.check else "wrote"} {args.out}: {count} records')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
