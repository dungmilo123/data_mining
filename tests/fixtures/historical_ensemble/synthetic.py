"""Deterministic synthetic rows shared by parity and cross-version checks.

Raw fields deliberately contain nested HTML entities, Unicode, mixed case and
irregular whitespace.  Only the historical loader decode is applied when
building reference frames/views, so the cleaner's second decode remains
observable.  No production module is imported here.
"""
from __future__ import annotations

import html

import numpy as np


TRAIN = [
    {'id': '1', 'title': 'Logic &amp;amp; Models of Reasoning', 'venue': 'cav',
     'year': 1998, 'authors': 'Alice Smith, Bob Jones', 'Label': 5},
    {'id': '2', 'title': '  Model   Checking &amp;lt;Systems&amp;gt; ', 'venue': 'cav',
     'year': 2005, 'authors': ' Alice Smith ,  Carol Nguyễn ', 'Label': 4},
    {'id': '3', 'title': 'Données &amp; Équations', 'venue': 'lics',
     'year': 2012, 'authors': 'Bob Jones', 'Label': 3},
    {'id': '4', 'title': 'Program Synthesis with Constraints', 'venue': 'kr',
     'year': None, 'authors': '', 'Label': 2},
    {'id': '5', 'title': 'Program Synthesis &amp;amp; Verification', 'venue': 'kr',
     'year': 2024, 'authors': 'José Álvarez, Alice Smith', 'Label': 5},
    {'id': '6', 'title': 'Graph Neural Reasoning', 'venue': 'lpnmr',
     'year': 2018, 'authors': '&amp;lt;Team&amp;gt; Member, Bob Jones', 'Label': 4},
    {'id': '7', 'title': 'logic &amp; models of reasoning', 'venue': 'cav',
     'year': 2021, 'authors': 'Alice Smith, Bob Jones', 'Label': 1},
    {'id': '8', 'title': 'Model checking systems', 'venue': 'cav',
     'year': 2000, 'authors': 'Carol Nguyễn, Alice Smith', 'Label': 3},
    {'id': '9', 'title': 'Données equations', 'venue': 'lics',
     'year': 2015, 'authors': 'Bob Jones', 'Label': 4},
    {'id': '10', 'title': 'Constraint synthesis', 'venue': 'kr',
     'year': 2019, 'authors': '', 'Label': 2},
    {'id': '11', 'title': 'Verification and synthesis', 'venue': 'kr',
     'year': 2022, 'authors': 'José Álvarez, Alice Smith', 'Label': 5},
    {'id': '12', 'title': 'Graph reasoning', 'venue': 'lpnmr',
     'year': None, 'authors': '&amp;lt;Team&amp;gt; Member, Bob Jones', 'Label': 3},
    {'id': '13', 'title': 'Logic models', 'venue': 'cav',
     'year': 2003, 'authors': 'Dana White', 'Label': 1},
    {'id': '14', 'title': 'Model systems', 'venue': 'cav',
     'year': 2006, 'authors': 'Dana White', 'Label': 2},
    {'id': '15', 'title': 'Équations données', 'venue': 'lics',
     'year': 2011, 'authors': 'Carol Nguyễn, Alice Smith', 'Label': 4},
    {'id': '16', 'title': 'Synthesis constraints', 'venue': 'kr',
     'year': 2023, 'authors': 'Bob Jones', 'Label': 5},
    {'id': '17', 'title': 'Verification synthesis', 'venue': 'kr',
     'year': 2017, 'authors': 'José Álvarez, Alice Smith', 'Label': 3},
    {'id': '18', 'title': 'Graph neural reasoning', 'venue': 'lpnmr',
     'year': 2014, 'authors': '&amp;lt;Team&amp;gt; Member, Bob Jones', 'Label': 2},
    {'id': '19', 'title': 'Logic &amp;amp; models', 'venue': 'cav',
     'year': 2009, 'authors': 'Alice Smith, Bob Jones', 'Label': 4},
    {'id': '20', 'title': 'Model checking', 'venue': 'cav',
     'year': 2020, 'authors': 'Dana White', 'Label': 5},
]

TEST = [
    {'id': '900', 'title': 'Logic models &amp; reasoning', 'venue': 'cav',
     'year': 2025, 'authors': 'Zoe Unknown, Alice Smith', 'Label': 5},
    {'id': '901', 'title': 'Unseen synthesis words', 'venue': 'new-venue',
     'year': None, 'authors': '', 'Label': 1},
    {'id': '902', 'title': 'Graph verification', 'venue': 'lpnmr',
     'year': 1990, 'authors': 'New Person, Bob Jones', 'Label': 3},
    {'id': '999', 'title': 'Données &amp;amp; équations', 'venue': 'lics',
     'year': 2030, 'authors': 'Zoe Unknown', 'Label': 4},
    {'id': '1000', 'title': 'Model checking systems', 'venue': 'cav',
     'year': 2026, 'authors': 'Alice Smith', 'Label': 2},
    {'id': '903', 'title': 'Constraint &amp; synthesis', 'venue': 'kr',
     'year': 2016, 'authors': 'New Person, Bob Jones', 'Label': 5},
]


def decoded(row):
    """Apply exactly one historical loader decode to text fields."""
    return {**row, 'title': html.unescape(row['title']),
            'venue': html.unescape(row['venue']),
            'authors': html.unescape(row['authors'])}


def embeddings(rows, seed=20261024, offset=0):
    rng = np.random.default_rng(seed + offset)
    values = rng.normal(size=(len(rows), 768))
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    return values
