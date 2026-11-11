"""Independent reference implementation of the competition metric (assignment_data_mining_261.md,
section 4), written from the rules only: no numpy and nothing imported from reading_priority."""
import math
import random


def reference(ids, priorities, ratings):
    """(score, Q, R) for one split. ids are compared as text; ratings are the true labels 1-5."""
    rows = [(str(i), p, r) for i, p, r in zip(ids, priorities, ratings)]
    worthwhile = sum(1 for _, _, r in rows if r > 1)  # counted over the whole split, before exclusion
    # Insertion sort: higher priority first, equal priorities by ascending id as text.
    selected = []
    for row in rows:
        if not row[1] > 0:
            continue
        pos = 0
        while pos < len(selected):
            other = selected[pos]
            if row[1] > other[1] or (row[1] == other[1] and row[0] < other[0]):
                break
            pos += 1
        selected.insert(pos, row)
    num = den = 0.0
    found = 0
    for r_pos, (_, _, rating) in enumerate(selected, start=1):
        w = 1 / math.log2(r_pos + 1)
        num += w * (rating - 1) / 4
        den += w
        found += rating > 1
    q = num / den if den else 0.0
    r = found / worthwhile if worthwhile else 0.0
    s = 2 * q * r / (q + r) if q > 0 and r > 0 else 0.0
    return s, q, r


def random_cases(seed, n_cases):
    """Small random splits with tie-prone priorities and ids whose text and numeric order differ."""
    rng = random.Random(seed)
    for _ in range(n_cases):
        size = rng.randrange(1, 40)
        ids = (["1000", "999", "1", "001", "20", "3"] + [f"{rng.randrange(10**6)}" for _ in range(size)])[:size]
        ids = list(dict.fromkeys(ids))  # unique ids, as in the competition
        priorities = [rng.choice([0, 0, 0.5, 1, 1, 2, 7.25, 10]) for _ in ids]
        ratings = [rng.randrange(1, 6) for _ in ids]
        yield ids, priorities, ratings
