# Sprint 4 experiment protocol

Written on 2026-11-30 **before** graph expansion, re-ranking or HyDE were implemented. Anything
changed after seeing results is listed under "Deviations" at the end.

## Datasets
- **Development:** `flask_v2.jsonl` (51 answerable). Used for every comparison and the sweep.
- **Held-out:** `flask_heldout.jsonl` (33), SHA-256 prefix `6f08124a0856eb74`. Questions and gold
  targets written from the source code, not from the code graph. Run only the configurations
  listed below on it, once. Never tune on it.

## Ladder (each row adds one component to the row above)
| row | pipeline |
|---|---|
| 3 | AST + BM25 + dense (RRF), as in Sprint 2 |
| 4 | row 3 + graph expansion: `calls` and `defines`, both directions, depth 1, resolved edges only, neighbours of the top 5, taking 3 of the top 10 places |
| 5 | row 4 + cross-encoder `BAAI/bge-reranker-base` over 30 candidates (10 of them may come from the graph) |
| 6 | row 5 + HyDE: `gemini-3.5-flash-lite` writes a code snippet; its embedding is a third ranked list |

## One component at a time
row 3 + reranker · row 3 + HyDE · dense only + reranker · row 5 with the smaller
`cross-encoder/ms-marco-MiniLM-L6-v2`

## Exploratory sweep (development set only)
One setting changed at a time from row 4: depth 2; `calls` only; `defines` only; plus
`inherits`; plus `tests`; plus ambiguous edges; 1 or 5 graph places; incoming only; outgoing only.

## Analysis
- MRR, Recall@1/5/10 and file recall, overall and per question category.
- Paired bootstrap (10,000 resamples, 95%) of each run against row 3. A difference is called
  "shown" only if its interval excludes zero.
- Latency per question, and language-model tokens for HyDE.
- Row 4 changes only places 8-10 by design, so Recall@10 is the metric it can move.

## Decision rules
- Held-out runs: rows 3-6, the four one-at-a-time rows, and the single best sweep setting by
  development Recall@10 (ties broken by MRR).
- The default retriever for `codeatlas ask` changes only if a configuration beats row 3 on the
  held-out set with an interval excluding zero. Otherwise it stays hybrid.
- Negative results are reported as results.

## Deviations
1. **Default retriever not changed, although the rule was met.** On the held-out set the BGE
   re-ranker rows beat row 3 on MRR with intervals excluding zero (+0.107 [+0.009, +0.208]).
   The rule as written would then change the default of `codeatlas ask`. It was not applied,
   pending a team decision, because the rule was incomplete: it named no metric, no latency
   limit and no agreement with the development set. The same rows showed +0.004 to +0.009 on
   development (not shown), the pooled difference is +0.045 [-0.021, +0.111] (not shown), the
   lower bound is close to zero among many comparisons, and the cost is 8-15 s per question.
2. **Pooled analysis added after seeing the results** (labelled as such below).
3. One test-only bug fix between writing this protocol and running: HyDE returned a stray code
   fence for an empty reply. It did not affect any run.

## Results
| setup | dev MRR | dev R@10 | held-out MRR | held-out R@10 | s / question |
|---|---|---|---|---|---|
| row 3: hybrid (baseline) | 0.651 | 0.886 | 0.670 | 0.891 | 0.04-0.12 |
| row 4: + graph | 0.648 | 0.846 | 0.670 | 0.909 | 0.04-0.12 |
| row 5: + graph + re-ranker | 0.655 | 0.908 | 0.776 | 0.907 | 11-15 |
| row 6: + graph + re-ranker + HyDE | 0.674 | 0.908 | 0.776 | 0.922 | 8-20 |
| hybrid + HyDE | 0.742 | 0.886 | 0.658 | 0.876 | 1.2-1.4 |
| hybrid + re-ranker | 0.660 | 0.918 | 0.776 | 0.922 | 8-12 |
| dense + re-ranker | 0.659 | 0.912 | 0.779 | 0.907 | 8-12 |
| row 5 with MiniLM re-ranker | 0.723 | 0.879 | 0.714 | 0.907 | 1.4-2.2 |

Differences from row 3 whose 95% interval excludes zero:

| setup | development (51) | held-out (33) | pooled (84, after the fact) |
|---|---|---|---|
| hybrid + HyDE, MRR | **+0.091 [+0.040, +0.149]** | -0.011 [-0.106, +0.077] | +0.051 [+0.000, +0.103] |
| BGE re-ranker rows, MRR | +0.004 to +0.023, not shown | **+0.107 [+0.009, +0.208]** | +0.045 to +0.056, not shown |
| graph expansion | not shown | not shown | not shown |

Sweep (development): no variant beat row 3 on Recall@10; `defines` only and 5 graph places were
worse with intervals excluding zero (Recall@10 and MRR respectively). Best variant: 1 graph place.

Why the graph did not help (development): hybrid misses 12 gold spans in its top 10. Resolved
one-hop `calls`/`defines` neighbours of the top 5 include 5 of them, adding ambiguous edges 8,
and all edge types at depth 2 all 12 - but in pools with a median of 8, 17 and 259 chunks. The
answers are reachable; choosing among the neighbours is what fails, and the re-ranker did not
solve it either.
