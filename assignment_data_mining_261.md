# Assignment Data Mining — 261

> Condensed from the supplied Kaggle Overview, Evaluation, and Rules text. Navigation, participation statistics, promotional content, and most general legal boilerplate are omitted. This is a practical reference, not a reproduction of the full rules.

**Competition:** [Assignment Data Mining — 261](https://www.kaggle.com/competitions/assignment-data-mining-261)

## 1. Task and data

Build a method that assigns a reading priority to every paper in the test collection. The objective is to bring useful papers forward while recommending a substantial proportion of worthwhile papers.

| Dataset | Papers | Labels |
| --- | ---: | --- |
| Training | 2,494 | Label from 1 to 5 |
| Test | 596 | Hidden |
| Public evaluation split | 298 | Hidden |
| Private evaluation split | 298 | Hidden |

Available metadata: **id, title, venue, year, authors, doi**. Training data additionally includes **Label**.

- Rating 1 means “do not read.”
- Ratings 2–5 indicate increasing reading priority.
- No additional labeling is required.
- Students do not know which test papers belong to the Public or Private split.

## 2. Required approach and deliverables

Teams may contain **up to five members**.

The implemented solution must use at least one substantive approach taught in class:

- Classification.
- Regression.
- Clustering.
- Itemset-based recommendation using frequent itemsets or association rules.

Combining approaches and adding techniques beyond the course scope is permitted when justified.

Submit:

1. **Kaggle predictions** in the required CSV format.
2. **A report** connecting domain understanding and data analysis to insights, solution choices, implementation, fair evaluation, error analysis, and conclusions.
3. **A GitHub repository** explaining the solution and providing instructions to reproduce the selected submission.

## 3. Submission format

Submit a CSV with **exactly two columns: id,priority**, and exactly one row for each of the **596 test IDs**.

~~~csv
id,priority
1488,9.25
2524,0
2344,7.12
997,8.50
~~~

The example is illustrative; the actual file must include every test ID exactly once.

| Priority | Meaning |
| --- | --- |
| 0 | Exclude the paper from the recommendation list |
| Positive | Recommend the paper; a higher number means earlier reading |

Every priority must be **finite and nonnegative**. Any nonnegative numeric scale is allowed; **[0, 10] is recommended**.

Priorities determine selection and order directly. They are **not converted into predicted ratings from 1 to 5**.

### Selection and ordering

The evaluator processes the Public and Private splits independently:

1. Exclude papers assigned priority 0.
2. Sort the remaining papers by descending priority.
3. Break priority ties by ascending paper ID, **treated as text**.
4. Assign reading positions starting at 1.

There is **no fixed shortlist cutoff**. Every positive-priority paper is included in its split’s recommendation list.

## 4. Evaluation metric

The competition score is the harmonic mean of **relevance** and **coverage**, with equal importance. Scores range from 0 to 1; higher is better.

### Relevance

For a recommended paper at position \(r\), let \(y_r\) be its hidden true rating. Define usefulness gain and position weight as:

$$
g_r=\frac{y_r-1}{4},
\qquad
w_r=\frac{1}{\log_2(r+1)}.
$$

| True rating | Usefulness gain |
| ---: | ---: |
| 1 | 0 |
| 2 | 0.25 |
| 3 | 0.50 |
| 4 | 0.75 |
| 5 | 1 |

For \(m\) recommended papers:

$$
Q=
\frac{\sum_{r=1}^{m}w_rg_r}
{\sum_{r=1}^{m}w_r}.
$$

Consequences:

- Higher-rated papers placed earlier improve relevance.
- A recommended rating-1 paper contributes zero gain while adding its position weight to the denominator.
- Swapping papers with equal true ratings does not change relevance.
- An empty recommendation list has relevance 0.
- Relevance is not normalized against an ideal ranking. A perfectly ordered list containing ratings below 5 can still have relevance below 1.

### Coverage

A worthwhile paper has a hidden true rating greater than 1.

$$
R=
\frac{
\#\{\text{recommended papers with true rating}>1\}
}{
\#\{\text{all papers in the evaluated split with true rating}>1\}
}.
$$

- Worthwhile papers assigned priority 0 remain in the denominator.
- Recommending rating-1 papers adds no coverage.
- Reordering the same selected papers does not change coverage.
- If the split contains no worthwhile papers, coverage is defined as 0.
- Coverage uses paper IDs and hidden ratings. **Title similarity is not part of this detailed metric definition.**

### Final score

$$
\mathrm{Score}=\frac{2QR}{Q+R}.
$$

If either component is zero, the final score is defined as 0.

For example, if \(Q=0.80\) and \(R=0.60\):

$$
\mathrm{Score}
=\frac{2(0.80)(0.60)}{0.80+0.60}
\approx 0.685714.
$$

### Source inconsistency

The supplied Overview says coverage is measured through title similarity across reading-list lengths. The detailed Evaluation explicitly defines coverage as recall of papers rated 2–5 and states that title similarity is not used.

The formulas above reproduce the **detailed Evaluation section**. The contradiction is retained here for visibility; the supplied text alone does not establish which description matches the evaluator implementation.

## 5. Leaderboards and assignment grading

- The **Public leaderboard** provides feedback during the competition.
- **Final competition ranking uses the Private leaderboard**.
- Public and Private scores are calculated independently and are not averaged for final ranking.
- Under the supplied foundational rules, a tied competition score is resolved in favor of the earlier-entered submission.

The final assignment grade is:

$$
\mathrm{AssignmentGrade}
=
0.60\,\mathrm{LeaderboardRankingGrade}
+
0.40\,\mathrm{ReportGrade}.
$$

The leaderboard ranking grade is converted from the final **Private leaderboard position using grading bands**. It is **not the raw competition score multiplied by 10**.

These 60%/40% grading weights are separate from the equal weighting of relevance and coverage in the competition metric.

Follow the deadlines and submission limits announced on Kaggle and the LMS. Report grades and final assignment grades are expected approximately two weeks after the assignment ends.

## 6. Key competition rules

The supplied text contains Kaggle’s foundational rules. They take precedence over competition-specific rules in the event of a conflict.

### Accounts and teams

- Submit using only **one unique Kaggle account**.
- Each team member must be a separate individual with a separate account.
- Join or form only **one team**, with no more than five members.
- Register individually and confirm team membership through Kaggle.
- Respect the daily submission limit specified on the competition page.
- A team merger must satisfy the team-size limit, combined historical submission allowance, applicable deadline, and other competition requirements.

### Data and fair participation

- Submissions must not use information from **hand labeling or human prediction of validation or test records**.
- Do not privately share competition code or data outside the team.
- Private code sharing between separate teams is prohibited unless an allowed team merger occurs.
- Do not cheat, interfere with the competition, or exploit the submission process.
- Submitted work must respect third-party intellectual property and other rights.

### Code sharing and licensing

- Publicly shared competition code must be made available through the competition’s Kaggle discussion forum or notebooks for all competitors.
- Under the supplied foundational rules, publicly shared competition code is licensed under an **Open Source Initiative-approved license that does not restrict commercial use**.
- Unless the competition-specific rules state otherwise, open-source code used to generate the submission must satisfy the same OSI-approved, commercial-use-permitting license requirement.

### Submission and reproducibility

- Submit before the stated deadline and comply with the required format.
- Kaggle’s selected final submission is used for final leaderboard placement; Kaggle may automatically select one if the participant does not.
- The host or Kaggle may request code and documentation to verify compliance.
- The host may disqualify noncompliant submissions.

## 7. Details absent from the supplied text

The pasted material refers to the following details without providing their actual values or full content:

- Exact calendar deadlines and time zones.
- Daily submission limit and any final-submission selection limit.
- Private-rank-to-grade conversion bands.
- Full report grading rubric.
- Any competition-specific policy on external data, metadata enrichment, pretrained models, or AI tools.

These details have not been inferred or filled in.

## Sources

- [Competition Overview and Evaluation](https://www.kaggle.com/competitions/assignment-data-mining-261/overview): supplied directly in the chat.
- [Competition Rules](https://www.kaggle.com/competitions/assignment-data-mining-261/rules): supplied in the attached “Pasted text.txt.”

