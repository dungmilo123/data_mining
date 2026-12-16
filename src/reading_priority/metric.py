"""Local re-implementation of the competition metric (see assignment_data_mining_261.md, section 4)."""
import numpy as np


def score(ids, priority, rating):
    """Return (score, relevance Q, coverage R) for one evaluation split."""
    ids = np.asarray(ids).astype(str)
    priority = np.asarray(priority, dtype=float)
    rating = np.asarray(rating, dtype=float)

    sel = priority > 0
    n_worth = int((rating > 1).sum())
    if sel.sum() == 0 or n_worth == 0:
        return 0.0, 0.0, 0.0

    # Sort by descending priority, ties broken by ascending id as text.
    s_ids, s_pri, s_rat = ids[sel], priority[sel], rating[sel]
    order = np.lexsort((s_ids, -s_pri))
    gain = (s_rat[order] - 1) / 4
    w = 1 / np.log2(np.arange(1, len(order) + 1) + 1)

    q = float((w * gain).sum() / w.sum())
    r = float((s_rat > 1).sum() / n_worth)
    if q == 0 or r == 0:
        return 0.0, q, r
    return 2 * q * r / (q + r), q, r
