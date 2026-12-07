# Improvement experiment: put callers first for "who calls X" questions

Written on 2026-11-30 **before** the retriever below was implemented or run.

## Why
"Who calls X" questions are weak for dense and hybrid search on both repositories. After Sprint 5,
PLAN.md recorded an idea to test on new questions: graph call sites help reference questions
(exploratory, n=9). The second repository's questions are new with respect to that idea.

## What
A `callers` retriever that wraps another one:
1. If the Sprint 5 router calls the question a reference question, take the code names in it.
2. Find the indexed functions and classes with those names and their incoming `calls` and
   `inherits` edges.
3. Put the chunks holding those call sites first, keeping at least 2 places for the base results.
   Order: names as mentioned; resolved before ambiguous; non-test before test; file and line.
4. Otherwise, or with no callers found, return the base results unchanged.

All other questions give identical results by construction. The router rules, name extraction and
ordering come from Sprint 5 and are not changed.

## Comparison
`callers(hybrid)` against `hybrid`, on `steam_v1` (primary), `flask_v2` and `flask_heldout`;
also shown beside the re-ranker on reference questions. MRR and Recall@10 on reference questions,
paired bootstrap (95%).

## Decision rule
Make `callers(hybrid)` the default for `ask` only if, on `steam_v1` reference questions, the MRR
interval excludes zero **and** neither metric falls on any of the three sets.

## Honesty notes
- The author had seen the second repository's per-category results, including the weakness of
  hybrid on reference questions, before writing the code.
- `flask_heldout` has been used twice before; it is a check here, nothing is chosen from it.
- Reference samples are small (9 on the second repository).

## Deviations
1. The first run stopped at once: the eval's config schema did not accept the new retriever type.
   Fixed; no question had been scored with it.

## Results (2026-11-30)
MRR / Recall@10, `hybrid` -> `callers(hybrid)`:

| set | reference questions | change in MRR [95%] | change in R@10 [95%] | all questions, MRR |
|---|---|---|---|---|
| steam_v1 (n=9) | 0.301 / 0.656 -> 0.926 / 0.978 | +0.625 [+0.431, +0.792] | +0.322 [+0.126, +0.526] | 0.604 -> 0.712 |
| flask_v2 (n=4) | 0.188 / 0.875 -> 1.000 / 1.000 | +0.812 [+0.750, +0.873] | +0.125 [+0.000, +0.375] | 0.651 -> 0.714 |
| flask_heldout (n=5) | 0.313 / 0.883 -> 0.840 / 0.933 | +0.527 [+0.260, +0.753] | +0.050 [+0.000, +0.150] | 0.670 -> 0.749 |

Pooled over 18 reference questions: MRR +0.639 [+0.503, +0.757], R@10 +0.203 [+0.083, +0.337].
No question got worse on either measure; no other category changed.

Against the re-ranker (earlier runs), reference MRR: steam 0.926 vs 0.685, flask_v2 1.000 vs
0.333, held-out 0.840 vs 0.550, at milliseconds instead of about 9 seconds.

**Decision: the rule is met, so `ask` now uses `callers(hybrid)` by default.** Evaluation configs
are unchanged.

### What this does not show
- Every reference question names the function exactly ("What calls X?"). Vaguer wording, or a
  question the router does not recognise, gets plain hybrid.
- It depends on the graph: dynamic calls are missed, and ambiguous edges can bring in wrong
  callers (about half were right in Flask library code).
- Answer quality with this retriever has not been measured.
