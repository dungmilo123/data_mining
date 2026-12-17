#!/usr/bin/env python3
"""Generate the report's figures and Typst tables from committed repository evidence.

Reads only committed files: datasets/*.csv, _submited_container/*/score.json and config.json,
_submited_container/khoalemodel_pair_l2/{config,score,confirm,matched,baseline_confirm,
baseline_matched,fit}.json, method-log.md, and abstract.md where noted.

Run from the repository root:
    uv run --frozen python report/generate_assets.py
or with any Python 3.10+ interpreter (standard library only).
"""
from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
DATASETS = ROOT / "datasets"
CONTAINERS = ROOT / "_submited_container"
BRANCH = CONTAINERS / "khoalemodel_pair_l2"
FIGURES = REPORT / "figures"
TABLES = REPORT / "tables"
FIGURES.mkdir(exist_ok=True)
TABLES.mkdir(exist_ok=True)


# --------------------------------------------------------------------------- helpers
def esc(text) -> str:
    """Escape text for Typst markup."""
    s = str(text)
    for ch in "\\#$*_`<>@[]":
        s = s.replace(ch, "\\" + ch)
    return s


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}"


def metric(ids, priority, rating):
    """Local copy of reading_priority.metric.score (stdlib, for reference points)."""
    sel = [p > 0 for p in priority]
    n_worth = sum(1 for r in rating if r > 1)
    if not any(sel) or n_worth == 0:
        return 0.0, 0.0, 0.0
    chosen = [(str(i), float(p), float(r)) for i, p, r, s in zip(ids, priority, rating, sel) if s]
    # Descending priority, ties by ascending id as text.
    chosen.sort(key=lambda t: (-t[1], t[0]))
    num = den = 0.0
    for pos, (_, _, r) in enumerate(chosen, 1):
        w = 1.0 / math.log2(pos + 1)
        num += w * (r - 1) / 4
        den += w
    q = num / den
    rec = sum(1 for _, _, r in chosen if r > 1)
    r_cov = rec / n_worth
    score = 0.0 if q == 0 or r_cov == 0 else 2 * q * r_cov / (q + r_cov)
    return score, q, r_cov


def write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


# --------------------------------------------------------------------------- SVG helpers
INK = "#1f2933"
MUTED = "#52606d"
GRID = "#d9e2ec"
BLUE = "#2f6f9f"
LIGHT_BLUE = "#9fb3c8"
ORANGE = "#c96a3b"
GREEN = "#3f7d5c"


def svg_frame(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="IBM Plex Serif, Georgia, serif">'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
        f"{body}</svg>\n"
    )


def text(x, y, s, size=13, fill=INK, anchor="start", weight="normal") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
    )


def bar_chart_labels(path: Path, title: str, labels: list[str], counts: list[int]) -> None:
    w, h = 680, 300
    left, right, top, bottom = 60, 30, 42, 58
    plot_w, plot_h = w - left - right, h - top - bottom
    mx = max(counts)
    body = [text(20, 26, title, 15, INK, weight="bold")]
    for i in range(5):
        val = mx * i / 4
        y = top + plot_h - plot_h * i / 4
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        body.append(text(left - 8, y + 4, f"{val:.0f}", 11, MUTED, anchor="end"))
    slot = plot_w / len(labels)
    bw = slot * 0.56
    for i, (lab, c) in enumerate(zip(labels, counts)):
        x = left + slot * i + (slot - bw) / 2
        bh = plot_h * c / mx
        y = top + plot_h - bh
        color = ORANGE if lab == "1" else BLUE
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
        body.append(text(x + bw / 2, y - 6, str(c), 12, INK, anchor="middle", weight="bold"))
        body.append(text(x + bw / 2, h - bottom + 20, lab, 12, INK, anchor="middle"))
        share = 100 * c / sum(counts)
        body.append(text(x + bw / 2, h - bottom + 36, f"{share:.1f}%", 10, MUTED, anchor="middle"))
    body.append(text(w / 2, h - 8, "Training label (1 = do not read; 2-5 = increasing reading priority)", 11, MUTED, anchor="middle"))
    write(path, svg_frame(w, h, "".join(body)))


def grouped_hbar(path: Path, title: str, categories: list[str], series_a: list[float], series_b: list[float],
                 label_a: str, label_b: str, xmax: float | None = None, xlabel: str = "share of split (%)") -> None:
    w = 680
    row_h, top, bottom, left, right = 38, 62, 46, 86, 56
    h = top + bottom + row_h * len(categories)
    plot_w = w - left - right
    mx = xmax or max(series_a + series_b) * 1.15
    body = [text(20, 26, title, 15, INK, weight="bold")]
    # legend
    lx = left
    body.append(f'<rect x="{lx}" y="39" width="12" height="12" fill="{BLUE}"/>')
    body.append(text(lx + 17, 50, label_a, 11, MUTED))
    lx += 150
    body.append(f'<rect x="{lx}" y="39" width="12" height="12" fill="{ORANGE}"/>')
    body.append(text(lx + 17, 50, label_b, 11, MUTED))
    for i, cat in enumerate(categories):
        y0 = top + i * row_h
        if i % 2 == 0:
            body.append(f'<rect x="{left}" y="{y0 - 2:.1f}" width="{plot_w}" height="{row_h}" fill="#f7fafc"/>')
        body.append(text(left - 10, y0 + 21, cat, 12, INK, anchor="end"))
        for j, (vals, color) in enumerate(((series_a, BLUE), (series_b, ORANGE))):
            v = vals[i]
            bw = plot_w * v / mx
            y = y0 + 5 + j * 13
            body.append(f'<rect x="{left}" y="{y:.1f}" width="{max(bw, 0.5):.1f}" height="10" fill="{color}" rx="1"/>')
            body.append(text(left + bw + 5, y + 9, f"{v:.1f}%", 10, MUTED))
    body.append(f'<line x1="{left}" y1="{top + row_h * len(categories) - 2}" x2="{left + plot_w}" y2="{top + row_h * len(categories) - 2}" stroke="{GRID}"/>')
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        x = left + plot_w * frac
        body.append(text(x, h - 18, f"{mx * frac:.0f}%", 10, MUTED, anchor="middle"))
    body.append(text(left + plot_w / 2, h - 4, xlabel, 10, MUTED, anchor="middle"))
    write(path, svg_frame(w, h, "".join(body)))


def year_chart(path: Path, years: list[int], train_pct: list[float], test_pct: list[float]) -> None:
    w, h = 680, 300
    left, right, top, bottom = 56, 24, 52, 58
    plot_w, plot_h = w - left - right, h - top - bottom
    mx = max(train_pct + test_pct) * 1.12
    body = [text(20, 26, "Year distribution shifts toward earlier years in the test split", 15, INK, weight="bold")]
    body.append(f'<rect x="{left}" y="34" width="12" height="12" fill="{BLUE}"/>')
    body.append(text(left + 17, 45, "Train (% of 2,494)", 11, MUTED))
    body.append(f'<rect x="{left + 180}" y="34" width="12" height="12" fill="{ORANGE}"/>')
    body.append(text(left + 197, 45, "Test (% of 596)", 11, MUTED))
    for i in range(5):
        y = top + plot_h - plot_h * i / 4
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" stroke="{GRID}"/>')
        body.append(text(left - 8, y + 4, f"{mx * i / 4:.0f}%", 10, MUTED, anchor="end"))
    slot = plot_w / len(years)
    bw = slot * 0.32
    for i, (yr, a, b) in enumerate(zip(years, train_pct, test_pct)):
        x0 = left + slot * i + (slot - 2 * bw - 2) / 2
        for j, (v, color) in enumerate(((a, BLUE), (b, ORANGE))):
            x = x0 + j * (bw + 2)
            bh = plot_h * v / mx
            body.append(f'<rect x="{x:.1f}" y="{top + plot_h - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}"/>')
        body.append(text(left + slot * i + slot / 2, h - bottom + 18, str(yr), 10, INK, anchor="middle"))
    body.append(text(w / 2, h - 8, "Year", 11, MUTED, anchor="middle"))
    write(path, svg_frame(w, h, "".join(body)))


def model_progress_chart(path: Path, names: list[str], scores: list[float], extra_name: str | None = None,
                         extra_score: float | None = None, extra_label: str = "") -> None:
    w, h = 680, 300
    left, right, top, bottom = 62, 30, 46, 66
    plot_w, plot_h = w - left - right, h - top - bottom
    vals = scores + ([extra_score] if extra_score is not None else [])
    lo, hi = 0.64, 0.665
    def ypos(v):
        return top + plot_h * (1 - (v - lo) / (hi - lo))
    body = [text(20, 26, "Cross-fit score progression of the reference submissions", 15, INK, weight="bold")]
    for i in range(6):
        v = lo + (hi - lo) * i / 5
        y = ypos(v)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" stroke="{GRID}"/>')
        body.append(text(left - 8, y + 4, f"{v:.3f}", 10, MUTED, anchor="end"))
    labels = names + ([extra_label] if extra_score is not None else [])
    all_scores = scores + ([extra_score] if extra_score is not None else [])
    slot = plot_w / len(labels)
    bw = slot * 0.52
    for i, (lab, val) in enumerate(zip(labels, all_scores)):
        x = left + slot * i + (slot - bw) / 2
        y = ypos(val)
        color = GREEN if (extra_name and i == len(labels) - 1) else BLUE
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{top + plot_h - y:.1f}" fill="{color}" rx="2"/>')
        body.append(text(x + bw / 2, y - 6, f"{val:.4f}", 11, INK, anchor="middle", weight="bold"))
        body.append(text(x + bw / 2, h - bottom + 18, lab, 11, INK, anchor="middle"))
    body.append(text(left - 8, top - 14, "score", 10, MUTED, anchor="end"))
    write(path, svg_frame(w, h, "".join(body)))


def l2_ablation_chart(path: Path, groups: list[str], base: list[float], current: list[float]) -> None:
    w, h = 620, 280
    left, right, top, bottom = 62, 30, 52, 62
    plot_w, plot_h = w - left - right, h - top - bottom
    lo, hi = 0.60, 0.67
    def ypos(v):
        return top + plot_h * (1 - (v - lo) / (hi - lo))
    body = [text(20, 26, "Effect of raising the ensemble L2 penalty from 0.04 to 0.05", 15, INK, weight="bold")]
    body.append(f'<rect x="{left}" y="34" width="12" height="12" fill="{LIGHT_BLUE}"/>')
    body.append(text(left + 17, 45, "L2 = 0.04", 11, MUTED))
    body.append(f'<rect x="{left + 130}" y="34" width="12" height="12" fill="{BLUE}"/>')
    body.append(text(left + 147, 45, "L2 = 0.05 (current)", 11, MUTED))
    for i in range(4):
        v = lo + (hi - lo) * i / 3
        y = ypos(v)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" stroke="{GRID}"/>')
        body.append(text(left - 8, y + 4, f"{v:.2f}", 10, MUTED, anchor="end"))
    slot = plot_w / len(groups)
    bw = slot * 0.26
    for i, (g, b, c) in enumerate(zip(groups, base, current)):
        cx = left + slot * (i + 0.5)
        for j, (v, color) in enumerate(((b, LIGHT_BLUE), (c, BLUE))):
            x = cx - bw - 3 + j * (bw + 6)
            y = ypos(v)
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{top + plot_h - y:.1f}" fill="{color}" rx="2"/>')
            body.append(text(x + bw / 2, y - 6, f"{v:.4f}", 10, INK, anchor="middle"))
        body.append(text(cx, h - bottom + 20, g, 12, INK, anchor="middle"))
    write(path, svg_frame(w, h, "".join(body)))


# --------------------------------------------------------------------------- data analysis
def load_data():
    train = read_csv(DATASETS / "train.csv")
    test = read_csv(DATASETS / "test.csv")
    train_enriched = read_csv(DATASETS / "train_enriched_reviewed_v3.csv")
    test_enriched = read_csv(DATASETS / "test_enriched_reviewed_v3.csv")
    return train, test, train_enriched, test_enriched


def norm_title(s: str) -> str:
    return re.sub(r"\W+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()


def build_data_assets():
    train, test, tr_en, te_en = load_data()
    y_train = [int(r["Label"]) for r in train]
    label_counts = Counter(y_train)
    n_train, n_test = len(train), len(test)

    # labels table + figure
    label_rows = []
    for lab in range(1, 6):
        c = label_counts[lab]
        label_rows.append([str(lab), str(c), pct(c / n_train), "no" if lab == 1 else "yes"])
    write(TABLES / "labels.typ", "\n".join([
        "#figure(",
        "  table(",
        "    columns: (auto, auto, auto, auto),",
        "    align: (center, right, right, right),",
        "    table.header([*Label*], [*Count*], [*Share*], [*Worthwhile (Label > 1)*]),",
        *[f"    [{r[0]}], [{r[1]}], [{r[2]}], [{r[3]}]," for r in label_rows],
        f"    [*Total*], [*{n_train}*], [*100.0%*], [*{pct(sum(y_train[i] > 1 for i in range(n_train)) / n_train)}*],",
        "  ),",
        "  caption: [Distribution of the 2,494 training labels. Rating 1 means \"do not read\"; ratings 2--5 are worthwhile papers counted in coverage.],",
        ") <tab:labels>",
    ]))
    bar_chart_labels(
        FIGURES / "label_distribution.svg",
        "Training labels: 36.2% of papers are rated 1 (do not read)",
        ["1", "2", "3", "4", "5"],
        [label_counts[i] for i in range(1, 6)],
    )

    # venue table + figure
    venues = ["kr", "cav", "lics", "iclp", "lpnmr"]
    tr_venue = Counter(r["venue"] for r in train)
    te_venue = Counter(r["venue"] for r in test)
    venue_rows, tr_share, te_share = [], [], []
    for v in venues:
        ys = [int(r["Label"]) for r in train if r["venue"] == v]
        mean_y = sum(ys) / len(ys) if ys else float("nan")
        pos = sum(y > 1 for y in ys) / len(ys) if ys else float("nan")
        venue_rows.append([
            v.upper(), str(tr_venue[v]), pct(tr_venue[v] / n_train), str(te_venue[v]), pct(te_venue[v] / n_test),
            f"{mean_y:.2f}", pct(pos),
        ])
        tr_share.append(100 * tr_venue[v] / n_train)
        te_share.append(100 * te_venue[v] / n_test)
    write(TABLES / "venues.typ", "\n".join([
        "#figure(",
        "  table(",
        "    columns: (auto, auto, auto, auto, auto, auto, auto),",
        "    align: (center, right, right, right, right, right, right),",
        "    table.header([*Venue*], [*Train n*], [*Train share*], [*Test n*], [*Test share*], [*Train mean label*], [*Train worthwhile*]),",
        *[f"    [{r[0]}], [{r[1]}], [{r[2]}], [{r[3]}], [{r[4]}], [{r[5]}], [{r[6]}]," for r in venue_rows],
        "  ),",
        "  caption: [Venue distribution and training-label statistics. ICLP appears 456 times in training but is absent from the 596 test papers; CAV and LICS are over-represented in test.],",
        ") <tab:venues>",
    ]))
    grouped_hbar(
        FIGURES / "venue_shift.svg",
        "Venue composition differs between training and test",
        [v.upper() for v in venues], tr_share, te_share, "Train", "Test",
        xmax=max(tr_share + te_share) * 1.18,
    )

    # year table + figure
    years = list(range(2016, 2027))
    tr_year = Counter(r["year"] for r in train)
    te_year = Counter(r["year"] for r in test)
    year_rows, tr_ys, te_ys = [], [], []
    for yr in years:
        yr = str(yr)
        tr_n, te_n = tr_year.get(yr, 0), te_year.get(yr, 0)
        tr_p, te_p = tr_n / n_train, te_n / n_test
        year_rows.append([yr, str(tr_n), pct(tr_p), str(te_n), pct(te_p)])
        if yr != "2026":
            tr_ys.append(100 * tr_p)
            te_ys.append(100 * te_p)
    write(TABLES / "years.typ", "\n".join([
        "#figure(",
        "  table(",
        "    columns: (auto, auto, auto, auto, auto),",
        "    align: (center, right, right, right, right),",
        "    table.header([*Year*], [*Train n*], [*Train share*], [*Test n*], [*Test share*]),",
        *[f"    [{r[0]}], [{r[1]}], [{r[2]}], [{r[3]}], [{r[4]}]," for r in year_rows],
        "  ),",
        "  caption: [Year distribution of training and test papers. The single 2026 training row is included; 2026 has no test rows.],",
        ") <tab:years>",
    ]))
    year_chart(FIGURES / "year_shift.svg", list(range(2016, 2026)), tr_ys, te_ys)

    # topic keyword table
    topic_patterns = [
        ("Machine learning", r"\b(machine learning|deep learning|reinforcement learning|representation learning)\b"),
        ("Neural / deep learning", r"\b(neural|deep learning|transformer|llm|language model)\b"),
        ("Explainable AI", r"\b(xai|explainab|interpretab)\b"),
        ("Answer set / logic programming", r"\b(answer set|asp|logic program|argumentation)\b"),
        ("Probabilistic reasoning", r"\b(probabilistic|bayesian|uncertainty|markov)\b"),
        ("Planning / agents", r"\b(planning|agent|game|temporal logic)\b"),
        ("Verification / synthesis", r"\b(verification|model checking|symbolic|synthesis|automata)\b"),
    ]
    topic_rows = []
    for name, pat in topic_patterns:
        rows = [int(r["Label"]) for r in train if re.search(pat, (r["title"] or "").lower())]
        if not rows:
            continue
        topic_rows.append([
            name, str(len(rows)), pct(len(rows) / n_train), f"{sum(rows) / len(rows):.2f}",
            pct(sum(y > 1 for y in rows) / len(rows)),
        ])
    topic_rows.sort(key=lambda r: -float(r[3]))
    write(TABLES / "topics.typ", "\n".join([
        "#figure(",
        "  table(",
        "    columns: (1fr, auto, auto, auto, auto),",
        "    align: (left, right, right, right, right),",
        "    table.header([*Title topic pattern*], [*Matches*], [*Share of train*], [*Mean label*], [*Worthwhile*]),",
        *[f"    [{esc(r[0])}], [{r[1]}], [{r[2]}], [{r[3]}], [{r[4]}]," for r in topic_rows],
        "  ),",
        "  caption: [Training-label signal of simple keyword patterns matched on the title (case-insensitive regular expressions). A title can match several patterns; these are descriptive, not model features.],",
        ") <tab:topics>",
    ]))

    # duplicates, front matter, enriched fields
    groups = defaultdict(list)
    for r in train:
        groups[norm_title(r["title"])].append(int(r["Label"]))
    dup_groups = {k: v for k, v in groups.items() if len(v) > 1}
    dup_rows = sum(len(v) for v in dup_groups.values())
    conflicting = sum(len(set(v)) > 1 for v in dup_groups.values())
    non_paper_train = [r for r in tr_en if r["is_paper"].strip().lower() == "false"]
    non_paper_test = [r for r in te_en if r["is_paper"].strip().lower() == "false"]
    non_paper_labels = Counter(r["Label"] for r in non_paper_train)
    # metric reference points on train
    ids = [r["id"] for r in train]
    pri_all = [1.0] * n_train
    s_all, q_all, r_all = metric(ids, pri_all, y_train)
    order = sorted(range(n_train), key=lambda i: (-y_train[i], ids[i]))
    pri_all_order = [0.0] * n_train
    for pos, i in enumerate(order, 1):
        pri_all_order[i] = float(n_train - pos + 1)
    s_ord, q_ord, r_ord = metric(ids, pri_all_order, y_train)
    worth = [i for i in range(n_train) if y_train[i] > 1]
    worth_order = sorted(worth, key=lambda i: (-y_train[i], ids[i]))
    pri_perf = [0.0] * n_train
    for pos, i in enumerate(worth_order, 1):
        pri_perf[i] = float(len(worth_order) - pos + 1)
    s_perf, q_perf, r_perf = metric(ids, pri_perf, y_train)

    # text and metadata characteristics / missingness
    def fill_rate(rows, key):
        return sum(1 for r in rows if (r.get(key) or "").strip()) / len(rows)

    exact_train = Counter(r["title"] for r in train)
    exact_groups = sum(v > 1 for v in exact_train.values())
    exact_rows = sum(v for v in exact_train.values() if v > 1)
    overlap = sum(1 for r in test if r["title"] in exact_train)
    avg_words_train = sum(len(r["title"].split()) for r in train) / n_train
    avg_words_test = sum(len(r["title"].split()) for r in test) / n_test
    text_rows = [
        ("title", pct(fill_rate(train, "title")), pct(fill_rate(test, "title")),
         f"mean {avg_words_train:.1f} / {avg_words_test:.1f} words"),
        ("venue", pct(fill_rate(train, "venue")), pct(fill_rate(test, "venue")),
         "5 train venues, 4 test venues (no ICLP)"),
        ("year", pct(fill_rate(train, "year")), pct(fill_rate(test, "year")),
         "train 2016--2026, test 2016--2025"),
        ("authors", pct(fill_rate(train, "authors")), pct(fill_rate(test, "authors")),
         "not used; no signal reported"),
        ("doi", pct(fill_rate(train, "doi")), pct(fill_rate(test, "doi")),
         "not used as a feature"),
        ("abstract (enriched)", pct(fill_rate(tr_en, "abstract")), pct(fill_rate(te_en, "abstract")),
         "not used; text hurt in experiments"),
        ("keywords (enriched)", pct(fill_rate(tr_en, "keywords")), pct(fill_rate(te_en, "keywords")),
         "not used; list-like text"),
        ("topics (enriched)", pct(fill_rate(tr_en, "topics")), pct(fill_rate(te_en, "topics")),
         "not used; list-like text"),
        ("Exact duplicate titles in train", f"{exact_groups} groups / {exact_rows} rows", "---",
         "0 test titles exactly match a train title"),
    ]
    write(TABLES / "text_meta.typ", "\n".join([
        "#figure(",
        "  table(",
        "    columns: (28%, 16%, 16%, 40%),",
        "    align: (left, right, right, left),",
        "    table.header([*Field*], [*Train fill rate*], [*Test fill rate*], [*Characteristics / decision*]),",
        *[f"    [{esc(a)}], [{esc(b)}], [{esc(c)}], [{esc(d)}]," for a, b, c, d in text_rows],
        "  ),",
        "  caption: [Missingness and basic text/metadata characteristics of the raw competition CSVs and enriched copies. Fill rate is the share of non-empty values.],",
        ") <tab:textmeta>",
    ]))

    data_summary = [
        ("Training papers / test papers", f"{n_train} / {n_test}"),
        ("Worthwhile training papers (Label > 1)", f"{sum(y > 1 for y in y_train)} ({pct(sum(y > 1 for y in y_train) / n_train)})"),
        ("Normalized duplicate title groups in train", f"{len(dup_groups)} groups, {dup_rows} rows"),
        ("Duplicate groups with conflicting labels", str(conflicting)),
        ("Non-paper rows (is_paper == false)", f"{len(non_paper_train)} train / {len(non_paper_test)} test"),
        ("Labels among non-paper training rows", ", ".join(f"{k}: {v}" for k, v in sorted(non_paper_labels.items()))),
        ("Enriched CSV columns (train / test)", f"{len(tr_en[0])} / {len(te_en[0])}"),
        ("Local metric: recommend everything (train)", f"{s_all:.3f} (Q {q_all:.3f}, R {r_all:.3f})"),
        ("Local metric: perfect order over all papers (train)", f"{s_ord:.3f} (Q {q_ord:.3f}, R {r_ord:.3f})"),
        ("Local metric: perfect selection + order (train)", f"{s_perf:.3f} (Q {q_perf:.3f}, R {r_perf:.3f})"),
    ]
    write(TABLES / "data_summary.typ", "\n".join([
        "#figure(",
        "  table(",
        "    columns: (1fr, auto),",
        "    align: (left, right),",
        "    table.header([*Quantity*], [*Value*]),",
        *[f"    [{esc(a)}], [{esc(b)}]," for a, b in data_summary],
        "  ),",
        "  caption: [Data-quality summary computed from the committed CSV files, and reference metric values computed on all 2,494 training rows.],",
        ") <tab:datasummary>",
    ]))
    return {
        "n_train": n_train, "n_test": n_test, "label_counts": dict(label_counts),
        "venues": {v: {"train": tr_venue[v], "test": te_venue[v]} for v in venues},
        "years": {str(yr): {"train": tr_year.get(str(yr), 0), "test": te_year.get(str(yr), 0)} for yr in years},
        "dup_groups": len(dup_groups), "dup_rows": dup_rows, "conflicting_dups": conflicting,
        "non_paper_train": len(non_paper_train), "non_paper_test": len(non_paper_test),
        "metric_all": [s_all, q_all, r_all], "metric_order_all": [s_ord, q_ord, r_ord],
        "metric_perfect": [s_perf, q_perf, r_perf],
    }


# --------------------------------------------------------------------------- model evidence
def build_model_assets():
    history_specs = [
        ("v1", "title-emb_ensemble", "Title ensemble: Ridge, SVR, kNN, logistic regression"),
        ("v2", "mse-ft-minilm_ensemble", "v1 + MiniLM MSE fine-tune (weight 2.5)"),
        ("v3a", "rank-ft-minilm_ensemble", "v2 with ranking-loss fine-tune (fallback)"),
        ("v3c", "rank-ft-3avg_ensemble", "v3a with three ranking fine-tunes (historical main; stale docs)"),
    ]
    history_rows = []
    score_paths = {}
    for ver, folder, desc in history_specs:
        sj = load_json(CONTAINERS / folder / "score.json")
        cf = sj["crossfit"]
        sel = sj["test_selection"]
        pb = sj["public_leaderboard"]["score"]
        history_rows.append([
            ver, desc, f"{cf['score']:.4f}", f"{cf['Q']:.4f} / {cf['R']:.4f}",
            f"{sel['n_positive']} ({sel['percent_selected']:.1f}%)", f"{pb:.5f}",
        ])
        score_paths[ver] = sj
    write(TABLES / "models.typ", "\n".join([
        "#figure(",
        "  table(",
        "    columns: (auto, 1fr, auto, auto, auto, auto),",
        "    align: (center, left, right, right, right, right),",
        "    table.header([*Ver.*], [*Method*], [*Cross-fit*], [*Q / R*], [*Selected test*], [*Public LB*]),",
        *[f"    [{esc(r[0])}], [{esc(r[1])}], [{r[2]}], [{r[3]}], [{r[4]}], [{r[5]}]," for r in history_rows],
        "  ),",
        "  caption: [Reference submissions recorded in each container's \"score.json\". Cross-fit is the shared 5-fold seed-42 protocol; public leaderboard values are external feedback on 298 rows and were not used for tuning.],",
        ") <tab:models>",
    ]))

    names = [r[0] for r in history_rows]
    scores = [score_paths[r[0]]["crossfit"]["score"] for r in history_rows]
    branch_score = load_json(BRANCH / "score.json")["score"]
    model_progress_chart(
        FIGURES / "model_progression.svg", names, scores,
        extra_name="branch", extra_score=branch_score, extra_label="pair_l2\n(dev)",
    )

    # branch config, weights, fit
    cfg = load_json(BRANCH / "config.json")
    score = load_json(BRANCH / "score.json")
    confirm = load_json(BRANCH / "confirm.json")
    matched = load_json(BRANCH / "matched.json")
    bconfirm = load_json(BRANCH / "baseline_confirm.json")
    bmatched = load_json(BRANCH / "baseline_matched.json")
    fit = load_json(BRANCH / "fit.json")

    weight_desc = {
        "tfidf_ridge": "Word (1--2) and char\\_wb (3--5) TF-IDF Ridge (alpha 10) on estimated gain",
        "minilm_venue_rank": "MiniLM-L6 pairwise ranker on \"venue | title\"; seed 137, boundary bonus 1.5",
        "mpnet_svr": "MPNet RBF-kernel SVR on frozen title vectors; C 1.2, epsilon 0.045",
        "specter2_dual_svr": "SPECTER2 dual-kernel SVR (55% proximity, 45% regression; bonus 0.45); C 2.5, epsilon 0.02",
        "bge_small_rank": "BGE-small pairwise ranker on title; seed 42, boundary bonus 0.9",
    }
    weight_rows = []
    for key, w in zip(cfg["components"], cfg["weights"]):
        weight_rows.append([key, f"{100 * w:.2f}%", weight_desc[key]])
    write(TABLES / "branch_weights.typ", "\n".join([
        "#figure(",
        "  table(",
        "    columns: (auto, auto, 1fr),",
        "    align: (left, right, left),",
        "    table.header([*Component*], [*Weight*], [*Training / features*]),",
        *[f"    [#raw(\"{r[0]}\")], [{r[1]}], [{r[2]}]," for r in weight_rows],
        "  ),",
        "  caption: [Ensemble components and weights in \"khoalemodel_pair_l2/config.json\" (sum 1.0). Both neural rankers average epochs 3 and 4 after four training epochs with AdamW, learning rate 4e-5, batch 48 and a pairwise logistic loss.],",
        ") <tab:branchweights>",
    ]))

    def row(protocol, setting, obj):
        return [protocol, setting, f"{obj['score']:.5f}", f"{obj['Q']:.4f}", f"{obj['R']:.4f}",
                f"{obj['selected']:.1f}"]

    eval_rows = [
        ["Development cross-fit", "L2 0.05, cutoff tuned", f"{score['score']:.5f}",
         f"{score['Q']:.4f}", f"{score['R']:.4f}", "n/a"],
        row("Development", "L2 0.05, fixed 64%", score["fixed"]),
        row("Grouped-title nested", "L2 0.05, learned weights/fraction", confirm["nested"]),
        row("Grouped-title nested", "equal weights 0.2, learned cutoff", confirm["equal"]),
        row("Grouped-title nested", "L2 0.04 baseline", bconfirm["nested"]),
        row("Venue-matched nested", "L2 0.05, learned weights/fraction", matched["nested"]),
        row("Venue-matched nested", "equal weights 0.2, learned cutoff", matched["equal"]),
        row("Venue-matched nested", "L2 0.04 baseline", bmatched["nested"]),
    ]
    write(TABLES / "branch_eval.typ", "\n".join([
        "#figure(",
        "  text(size: 9pt)[",
        "    #table(",
        "      columns: (22%, 38%, 10%, 9%, 9%, 12%),",
        "      align: (left, left, right, right, right, right),",
        "      table.header([*Protocol*], [*Setting*], [*Score*], [*Q*], [*R*], [*Mean selected*]),",
        *[f"      [{esc(r[0])}], [{esc(r[1])}], [{r[2]}], [{r[3]}], [{r[4]}], [{r[5]}]," for r in eval_rows],
        "    )",
        "  ],",
        "  caption: [Evaluation results for \"khoalemodel_pair_l2\" from its committed JSON files. The development cross-fit uses fold predictions from models trained without the scored fold, while the frozen ensemble weights were fitted on all development folds; the grouped-title and venue-matched protocols refit weights and selection inside each outer split and are the fairer comparisons. Mean selected is the mean number of positive priorities per held-out fold (about 499 rows for grouped-title folds, 596 rows for venue-matched draws).],",
        ") <tab:brancheval>",
    ]))

    # L2 ablation figure
    l2_ablation_chart(
        FIGURES / "l2_ablation.svg",
        ["Grouped titles", "Venue-matched"],
        [bconfirm["nested"]["score"], bmatched["nested"]["score"]],
        [confirm["nested"]["score"], matched["nested"]["score"]],
    )

    # per-fold settings table (grouped-title + venue-matched)
    fold_rows = []
    for label, data in (("Grouped", confirm), ("Venue-matched", matched)):
        for k, st in enumerate(data["settings"], 1):
            ws = ", ".join(f"{100 * w:4.1f}" for w in st["weights"])
            fold_rows.append([label, str(k), ws, f"{st['fraction']:.2f}", str(st["pairs"])])
    write(TABLES / "branch_folds.typ", "\n".join([
        "#figure(",
        "  text(size: 8.5pt)[",
        "    #table(",
        "      columns: (auto, auto, auto, auto, auto),",
        "      align: (left, center, center, right, right),",
        "      table.header([*Protocol*], [*Fold*], [*Weights (%)*], [*Fraction*], [*Pairs*]),",
        *[f"      [{r[0]}], [{r[1]}], [{r[2]}], [{r[3]}], [{r[4]}]," for r in fold_rows],
        "    )",
        "  ],",
        "  caption: [Outer-fold refits recorded in \"confirm.json\" and \"matched.json\". Weight column order is TF-IDF Ridge, MiniLM ranker, MPNet SVR, SPECTER2 SVR, BGE-small ranker.],",
        ") <tab:branchfolds>",
    ]))

    # method log table (rows with a numeric score)
    def split_md_row(line: str) -> list[str]:
        text = line.strip()
        if text.startswith("|"):
            text = text[1:]
        if text.endswith("|"):
            text = text[:-1]
        cells, buf, i = [], [], 0
        while i < len(text):
            ch = text[i]
            if ch == "\\" and i + 1 < len(text) and text[i + 1] == "|":
                buf.append("|")
                i += 2
                continue
            if ch == "|":
                cells.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
            i += 1
        cells.append("".join(buf).strip())
        return cells

    def md_clean(cell: str) -> str:
        s = cell.strip()
        s = s.replace("`", "")
        s = s.replace("**", "")
        s = s.replace("\\|", "|")
        return s

    log_rows = []
    lines = (ROOT / "method-log.md").read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.startswith("| 2026-"):
            continue
        cells = split_md_row(line)
        if len(cells) < 8:
            continue
        date, method, _idea, sc, delta, public, status, folder = cells[:8]
        if sc == "—":
            continue
        row = [md_clean(x) for x in (date, method, sc, delta, public, status)]
        if row[5] == "best (main submission)":
            row[5] = "best (historical main; stale log)"
        log_rows.append(row)
    write(TABLES / "method_log.typ", "\n".join([
        "#figure(",
        "  text(size: 8pt)[",
        "    #set par(justify: false)",
        "    #table(",
        "      columns: (16%, 22%, 12%, 14%, 8%, 28%),",
        "      align: (left, left, right, right, right, left),",
        "      table.header([*Date*], [*Method*], [*Score*], [*Delta*], [*Public*], [*Status*]),",
        *[f"      [{esc(r[0])}], [{esc(r[1])}], [{esc(r[2])}], [{esc(r[3])}], [{esc(r[4])}], [{esc(r[5])}]," for r in log_rows],
        "    )",
        "  ],",
        "  caption: [Rows with a numeric score in the append-only \"method-log.md\". Dashes are left as recorded; deltas are against the best method at the time, and the project notes place the noise level of one cross-fit score at about 0.007. Status labels are taken from the stale log, where the v3c row is still called main; that row is marked historical here.],",
        ") <tab:methodlog>",
    ]))

    return {
        "history": {r[0]: score_paths[r[0]]["crossfit"] for r in history_rows},
        "branch_config": cfg, "branch_score": score, "branch_confirm": confirm,
        "branch_matched": matched, "baseline_confirm": bconfirm, "baseline_matched": bmatched,
        "branch_fit": fit, "history_rows": history_rows, "method_log_rows": log_rows,
    }


def main():
    data_stats = build_data_assets()
    model_stats = build_model_assets()
    stats = {"data": data_stats, "models": model_stats}
    write(REPORT / "generated_stats.json", json.dumps(stats, indent=2) + "\n")
    print("wrote figures:", ", ".join(sorted(p.name for p in FIGURES.glob("*.svg"))))
    print("wrote tables:", ", ".join(sorted(p.name for p in TABLES.glob("*.typ"))))


if __name__ == "__main__":
    main()
