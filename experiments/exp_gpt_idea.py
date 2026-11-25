"""Test whether the abstract's stated contribution adds signal beyond the title.

Select one sentence with an explicit contribution cue (e.g. "we introduce"),
preferring the one with the most title terms. Use the text after that cue as an
extra word TF-IDF block in the baseline Ridge. The title-only Ridge is a matched
control. Rows without a cue have a zero contribution feature vector.

Use the cached v3c folds, predictions and six baseline title embeddings. Only
training rows enter the fits. Each fold fits its own TF-IDF and Ridge. The
standard v3c OOF calibration, cutoff tuning and paired bootstrap are used.
Weight 1.0 is the primary comparison, with 0.5 and 2.0 as sensitivity checks.

Usage: uv run --frozen python experiments/exp_gpt_idea.py [--boot 100]
"""

import argparse
import json
import os
import re

THREADS = os.environ.get("DM_THREADS", "2")
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = THREADS

import numpy as np  # noqa: E402
from scipy.linalg import solve  # noqa: E402
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import KernelCenterer, OneHotEncoder  # noqa: E402

ALPHA = 8.0
CONTRIBUTION_KERNEL_WEIGHT = 2.0
PRIMARY_WEIGHT = 1.0
WEIGHTS = (PRIMARY_WEIGHT, 0.5, 2.0)
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+")
TOKEN = re.compile(r"\b\w\w+\b")
CUE = re.compile(
    r"\b(?:we|(?:this|our) (?:paper|work|study))\s+(?:also\s+)?"
    r"(?:propose|introduce|present|develop|extend|design|implement|demonstrate|show|prove|provide)s?\b",
    re.IGNORECASE,
)


def terms(text):
    return set(TOKEN.findall(text.lower())) - ENGLISH_STOP_WORDS


def contribution(title, abstract):
    """Return text after the best-matching cue, with sentence order breaking ties."""
    title_terms = terms(title)
    best_text, best_overlap = "", -1
    for sentence in SENTENCE_BREAK.split(abstract):
        cue = CUE.search(sentence)
        if cue is None:
            continue
        claim = " ".join(sentence[cue.end():].split(None, 80)[:80])
        claim_terms = terms(claim)
        overlap = len(title_terms & claim_terms)
        if claim_terms and overlap > best_overlap:
            best_text, best_overlap = claim, overlap
    return best_text


def cached_title_gram(paths, n_rows):
    """Sum linear embedding kernels, loading only the training rows of each block."""
    gram = np.zeros((n_rows, n_rows), dtype=np.float32)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing cached title embeddings: {path}")
        block = np.asarray(np.load(path, mmap_mode="r")[:n_rows], dtype=np.float32)
        if block.ndim != 2 or len(block) != n_rows:
            raise ValueError(f"Invalid title embedding shape in {path}: {block.shape}")
        gram += block @ block.T
    return gram


def add_sparse_gram(kaa, kba, vectorizer, fit_rows, valid_rows, weight=1.0):
    xa = vectorizer.fit_transform(fit_rows)
    xb = vectorizer.transform(valid_rows)
    kaa += weight * (xa @ xa.T).toarray()
    kba += weight * (xb @ xa.T).toarray()


def word_tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", dtype=np.float32)


def ridge_predict(kaa, kba, y):
    """Linear Ridge with an intercept, solved in the dual to avoid a wide dense design."""
    center = KernelCenterer()
    regularized = center.fit_transform(kaa)
    regularized.flat[::len(y) + 1] += ALPHA
    mean = y.mean()
    coefficients = solve(regularized, y - mean, assume_a="pos", overwrite_a=True)
    return mean + center.transform(kba) @ coefficients


def contribution_oof(embedding_gram, titles, claims, categories, y, folds):
    control, augmented = np.empty(len(y)), np.empty(len(y))
    for k in np.unique(folds):
        a, b = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        kaa = embedding_gram[np.ix_(a, a)]
        kba = embedding_gram[np.ix_(b, a)]
        add_sparse_gram(kaa, kba, word_tfidf(), titles[a], titles[b])
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                max_features=60000, dtype=np.float32)
        add_sparse_gram(kaa, kba, chars, titles[a], titles[b])
        cats = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
        add_sparse_gram(kaa, kba, cats, categories.iloc[a], categories.iloc[b])
        ratings = y[a].astype(np.float32)
        control[b] = ridge_predict(kaa, kba, ratings)

        n_claims = np.count_nonzero(claims[a] != "")
        if n_claims:
            add_sparse_gram(kaa, kba, word_tfidf(), claims[a], claims[b], CONTRIBUTION_KERNEL_WEIGHT)
        augmented[b] = ridge_predict(kaa, kba, ratings) if n_claims else control[b]
        print(f"  fold {k}: contribution cue in {n_claims}/{len(a)} fit rows, "
              f"{np.count_nonzero(claims[b] != '')}/{len(b)} validation rows", flush=True)
    return control, augmented


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=100, help="paired bootstrap replicates, or 0 to skip")
    args = ap.parse_args()
    if args.boot < 0 or args.boot == 1:
        ap.error("--boot must be 0 or at least 2")

    import v3c_harness as H
    from reading_priority.data import load_train
    from reading_priority.embed import EMB_MODELS, path

    c, v3c, _ = H.load_v3c()
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    paper = {"is_paper": np.asarray(c["is_paper_train"], dtype=bool)}
    tr = load_train(usecols=["id", "Label", "title", "abstract", "venue", "year", "is_paper",
                             "record_type", "paper_type", "publication_status"])
    if not np.array_equal(tr["id"].astype(str).to_numpy(), ids) or not np.array_equal(tr["Label"], y):
        raise ValueError("Enriched training rows and v3c OOF cache do not match")
    titles = tr["title"].fillna("").to_numpy()
    abstracts = tr["abstract"].fillna("")
    claims = np.array([contribution(title, abstract) for title, abstract in zip(titles, abstracts)], dtype=object)
    gram = cached_title_gram((path(model, "title") for model in EMB_MODELS), len(y))
    control, raw = contribution_oof(gram, titles, claims, H.B.cat_frame(tr), y, folds)

    ref = H.crossfit(v3c, y, folds, ids)
    print(f"v3c {ref['score']:.4f} Q {ref['Q']:.4f} R {ref['R']:.4f} folds "
          + " ".join(f"{s:.4f}" for s in ref["per_fold"]), flush=True)
    ref_boot = H.v3c_boot_reference(v3c, y, folds, ids, args.boot)[0] if args.boot else None
    print(f"AUC(y > 1), title-only {roc_auc_score(y > 1, control):.4f}, "
          f"with contributions {roc_auc_score(y > 1, raw):.4f}", flush=True)

    def report(name, pred):
        result = H.crossfit(pred, y, folds, ids)
        deltas = " ".join(f"{a - b:+.4f}" for a, b in zip(result["per_fold"], ref["per_fold"]))
        line = (f"{name:<29} {result['score']:.4f} ({result['score'] - ref['score']:+.4f}) "
                f"Q {result['Q']:.4f} R {result['R']:.4f} | fold deltas {deltas}")
        samples = H.boot(pred, y, folds, ids, args.boot) if args.boot else None
        if samples is not None:
            stats = H.paired(samples - ref_boot)
            line += f" | boot {stats['mean']:+.4f} +/- {stats['sd']:.4f} wins {stats['win']:.0%}"
        print(line, flush=True)
        return result["score"], samples

    weights = json.loads((H.CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
    cal = H.E.calibrate_oof(raw, y, folds)
    cal_control = H.E.calibrate_oof(control, y, folds)
    report("contribution Ridge alone", H.B.combine({"member": cal}, {"member": 1.0}, paper))
    control_pred = H.B.combine(dict(c["oof"], member=cal_control), dict(weights, member=PRIMARY_WEIGHT), paper)
    control_score, control_boot = report(f"v3c + title-only@{PRIMARY_WEIGHT}", control_pred)
    for wt in WEIGHTS:
        pred = H.B.combine(dict(c["oof"], member=cal), dict(weights, member=wt), paper)
        score, samples = report(f"v3c + contribution@{wt}", pred)
        if wt == PRIMARY_WEIGHT:
            line = f"Contribution vs matched title-only blend {score - control_score:+.4f}"
            if samples is not None:
                stats = H.paired(samples - control_boot)
                line += f" | boot {stats['mean']:+.4f} +/- {stats['sd']:.4f} wins {stats['win']:.0%}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
