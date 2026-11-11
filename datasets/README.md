# datasets/

Competition inputs, used read-only. All four CSVs are tracked in the repository, so a fresh clone
can reproduce every submission. The GitHub repository is private (team only): that is why the Kaggle
competition CSVs are committed, since the assignment forbids sharing the data outside the team.

| File | Rows | Source |
|---|---:|---|
| `train.csv` | 2,494 | Kaggle competition [Assignment Data Mining — 261](https://www.kaggle.com/competitions/assignment-data-mining-261), Data tab |
| `test.csv` | 596 | same |
| `train_enriched_reviewed_v3.csv` | 2,494 | metadata-enriched copy of `train.csv` (same ids and order, ~40 extra columns: `is_paper`, `record_type`, `paper_type`, `publication_status`, `venue_full_name`, `abstract`, ...). The competition's own metadata is only id, title, venue, year, authors, doi (+ Label); no script in this repo produces the enriched files and their origin is not recorded here. |
| `test_enriched_reviewed_v3.csv` | 596 | enriched copy of `test.csv`, same ids and order |

Expected SHA-256 (also in `src/reading_priority/data.py`, `SHA256`):

```
d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a  train.csv
d114e625fc0003c717d421bb4b2c90097fe2b4b141319394b8bacb6553edc032  test.csv
1aad0851cfb1a57f2f6f900ae5e7e6a4c8626e0bbd3b035639f534d5bc83a9f4  train_enriched_reviewed_v3.csv
cd43dbeacf0947976dd09737675ef530fedce0bfdb8475d40d5880805980bf24  test_enriched_reviewed_v3.csv
```

Check them (and the row counts, columns, ids and labels) with:

```
uv run --frozen python scripts/prepare_data.py --check
```

Nothing in the project writes to this folder; derived files go to `artifacts/`.
