# Faithfulness: protocol

Written 2026-12-01, **before** the judge was run on any answer. Results are appended at the end;
the parts above them are not edited to fit.

## Question
Do the cited lines show what each answer sentence says? The citation checker only proves that the
lines exist, were shown to the model and hold a named symbol.

## Measure
`eval-faithfulness` (`eval/faithfulness.py`, judge prompt version 1, unchanged): a model reads each
cited sentence next to the lines it cites and labels it `supported`, `partly` or `unsupported`.
Sentences without a passing citation are not judged, so the figures cover cited sentences only.
Reported per run: shares of the three labels, and the share of answers whose judged sentences are
all supported.

## Judge
`gemini-3.5-flash-lite`, **the same model that wrote the answers**. A model judging itself is
likely to be generous. No figure is to be quoted as established until a person has labelled the
sample and the agreement is known.

## Runs judged, in this order (the daily quota may end the list early)
| # | repository | run |
|---|---|---|
| 1-4 | second repository | one search + call sites first (default), one search, agent, router |
| 5-6 | Flask, development and held-out | one search |
| 7-8 | Flask, development and held-out | agent |

Held-out answers are only judged; nothing is changed because of them.

## Control: can the judge say no?
Written before looking at any label. 60 judged sentences of run 1 are each shown with the cited
code of **another** sentence that cites a different file (`eval-faithfulness --control`, seed 0).
The right label is almost always `unsupported`. This shows whether the judge rejects plainly wrong
evidence; it says nothing about subtle errors, so it does not replace the human sample.

## Human sample
40 sentences drawn from run 1 (seed 0), without the judge's labels. A person fills them in;
`eval-faithfulness --agreement` reports raw agreement, Cohen's kappa and how often the judge was
more generous.

## Comparison
Agent against one search (runs 3 and 2; runs 7-8 and 5-6): for each question both answered, the
share of its sentences labelled supported; paired bootstrap (95%) on the difference, per
repository and pooled.

## Predictions
1. Control: at least 90% of mismatched pairs are labelled `unsupported`.
2. Every run has at least 80% of cited sentences labelled `supported`.
3. The agent is not shown to differ from one search.

## Deviations
(none)

## Results (2026-12-01; judge not yet checked by a person)
| # | run | sentences judged | supported | partly | unsupported | answers fully supported |
|---|---|---|---|---|---|---|
| 1 | second repository, call sites first (default) | 91 | 0.923 | 0.077 | 0.000 | 0.854 of 48 |
| 2 | second repository, one search | 90 | 0.911 | 0.089 | 0.000 | 0.833 of 48 |
| 3 | second repository, agent | 137 | 0.854 | 0.146 | 0.000 | 0.673 of 49 |
| 4 | second repository, router | 100 | 0.850 | 0.150 | 0.000 | 0.729 of 48 |
| 5 | Flask development, one search | 115 (3 unjudged) | 0.922 | 0.070 | 0.009 | 0.833 of 48 |
| 6 | Flask held-out, one search | 62 | 0.936 | 0.065 | 0.000 | 0.875 of 32 |
| 7 | Flask development, agent | 158 | 0.823 | 0.171 | 0.006 | 0.529 of 51 |
| 8 | Flask held-out, agent | 82 | 0.866 | 0.134 | 0.000 | 0.667 of 30 |

**Control:** 57 of 60 mismatched pairs labelled `unsupported` (0.950), 1 `partly`, 2 `supported`.
Both accepted pairs show code that has nothing to do with the sentence, so the judge does
sometimes accept plainly wrong evidence.

**Agent minus one search** (share of an answer's sentences judged supported, paired by question):

| slice | n | difference [95% interval] | better / worse |
|---|---|---|---|
| second repository | 45 | -0.074 [-0.198, +0.054] | 5 / 13 |
| Flask, both sets | 77 | **-0.108 [-0.182, -0.037]** | 8 / 25 |
| pooled | 122 | **-0.095 [-0.161, -0.030]** | 13 / 38 |

| prediction | outcome |
|---|---|
| 1. at least 90% of mismatched pairs `unsupported` | holds (95%) |
| 2. every run at least 80% `supported` | holds (lowest 82%) |
| 3. the agent is not shown to differ from one search | **wrong**: less supported on Flask and pooled; not shown on the second repository alone |

Exploratory (looked at after the run):
- The agent writes more per answer (2.7-3.1 cited sentences against 1.9-2.4) and also has more
  supported sentences per answer (2.4-2.6 against 1.7-2.2). It says more, and by the judge's
  labels a larger part of what it says goes beyond the cited lines. "Answers fully supported"
  falls partly because longer answers have more chances to fail.

### How far to trust this
- The judge is the model that wrote the answers, and no person has labelled any sentence yet.
- "Unsupported" is almost never used on real answers (2 of 835), while the control shows the judge
  accepted 2 of 60 wrong pairs. Read the shares as the judge's opinion.
- The sample for a person comes from run 1, where 92% are labelled `supported`: expect only a
  handful of other labels among 40, so kappa will be unstable.

### Label the sample
The runs and the sample are under `results/`, which is not committed; they are on the machine that
ran them.
```
codeatlas review --sample results/faithfulness-r2a_rag_callers/20261201-155308 --out results/review/faithfulness.md
# tick one box per sentence, then:
codeatlas review --sample results/faithfulness-r2a_rag_callers/20261201-155308 --check results/review/faithfulness.md
```
