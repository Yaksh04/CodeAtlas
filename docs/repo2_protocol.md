# Second-repository experiment protocol

Written on 2026-11-30 **before** any search was run on this repository.

## Question
Do the retrieval conclusions drawn on Flask hold on a second, little-known repository?

## Repository
`Yaksh04/steam-game-success-predictor` @ `3220f6b776c40694a9bde8a5d1db3c34f77392b5`: a machine
learning pipeline and Streamlit app written by a team member. 29 Python files, 203 AST chunks.
Notebooks, Markdown reports and data files are not indexed.

Indexing it exposed one bug (imports of a `src` package never resolved). It was fixed before this
protocol; Flask's graph is unaffected.

## Questions
`datasets/steam_v1.jsonl`, built by `scripts/build_repo2_dataset.py`: 52 answerable, 8
unanswerable (file hash `c91b0d0db3d74b68`).
- Written by the AI assistant from reading the source; callers for reference questions were found
  with `git grep`, not with the code graph. The repository's author has **not** reviewed them.
- Reference-question gold spans are the non-test callers.
- Wording follows the Flask sets: conceptual questions avoid naming the target.

## Systems
Parameters are copied unchanged from the Flask configs. Nothing is tuned on this repository
during this experiment.

| name | pipeline |
|---|---|
| `bm25_fixed`, `bm25_ast` | lexical, both chunkers |
| `dense_fixed`, `dense_ast` | embeddings, both chunkers |
| `hybrid_ast` | BM25 + embeddings (the current default) |
| `graph` | hybrid + graph expansion |
| `rerank` | hybrid + BGE re-ranker |

HyDE and every answering system (one search, router, agent) send repository text or questions to
an outside model. They are **not run** until the repository's owner agrees.

## Measures
MRR, Recall@1/5/10, file recall; paired bootstrap (95%) on MRR; per-category tables. A difference
is "shown" only if the interval excludes zero. The re-ranker's and graph's effect is compared
with `hybrid_ast`.

## Predictions
Stated in advance, from the Flask results:
1. `dense_ast` beats `bm25_ast` (shown on Flask).
2. No shown difference between `dense_ast` and `hybrid_ast`, or between chunkers.
3. Neither `graph` nor `rerank` is shown to beat `hybrid_ast` on MRR.
4. Reference ("who calls X") questions are the weakest category for `dense_ast` and `hybrid_ast`.

## Limits known in advance
- The repository is small: 10 results are about 5% of it (about 1% of Flask), so recall will be
  high for every system and differences harder to see.
- One author wrote all questions; categories have few questions each.

## Deviations
(none)

## Results (2026-11-30)
52 answerable questions. Latency is the median per question on CPU.

| system | MRR | R@1 | R@5 | R@10 | file R@10 | median ms |
|---|---|---|---|---|---|---|
| hybrid_ast | 0.604 | 0.417 | 0.690 | 0.807 | 0.966 | 19 |
| bm25_fixed | 0.572 | 0.344 | 0.739 | 0.838 | 0.918 | 0.1 |
| bm25_ast | 0.569 | 0.375 | 0.664 | 0.759 | 0.934 | 0.1 |
| dense_fixed | 0.651 | 0.401 | 0.764 | 0.797 | 0.882 | 17 |
| dense_ast | 0.566 | 0.369 | 0.728 | 0.784 | 0.949 | 18 |
| graph | 0.608 | 0.417 | 0.690 | 0.821 | 0.942 | 19 |
| rerank | 0.649 | 0.405 | 0.723 | 0.830 | 0.984 | 9109 |

**No system is shown to differ from hybrid on MRR or R@10** (all 95% intervals include zero).

### Predictions against results
| # | prediction | outcome |
|---|---|---|
| 1 | dense beats BM25 on AST chunks | **wrong here**: MRR -0.002 [-0.096, +0.093] |
| 2 | no difference dense vs hybrid, or between chunkers | held (hybrid - dense +0.038 [-0.039, +0.113]; AST - fixed: dense -0.085 [-0.188, +0.018], BM25 -0.003 [-0.127, +0.119]) |
| 3 | neither graph nor re-ranker beats hybrid on MRR | held (graph +0.004 [-0.005, +0.013]; re-ranker +0.045 [-0.055, +0.143]) |
| 4 | reference questions are weakest for dense and hybrid | held for dense (0.189); hybrid (0.301) is second-weakest after change impact, which has 2 questions |

The one Flask finding that was shown there (dense over BM25) **did not carry over**.

### Reference questions (n=9; exploratory)
| system | MRR | R@10 |
|---|---|---|
| bm25_fixed | 0.732 | 0.978 |
| rerank | 0.685 | 0.918 |
| dense_fixed | 0.444 | 0.481 |
| bm25_ast | 0.331 | 0.874 |
| graph | 0.313 | 0.733 |
| hybrid_ast | 0.301 | 0.656 |
| dense_ast | 0.189 | 0.296 |

- Re-ranker over hybrid: MRR +0.384 [+0.204, +0.565], R@10 +0.263 [+0.104, +0.426].
- BM25 over dense (AST), R@10: +0.578 [+0.296, +0.852].
- Fixed windows beat AST chunks on MRR (BM25 +0.401, dense +0.256; intervals exclude zero).
- Graph expansion does little here by design: neighbours only take the last 3 of 10 places.

Many comparisons on 9 questions; expect some to look real by chance.

## Part 2: answers
Added on 2026-11-30, **before** any model was asked about this repository. Its owner agreed that
parts of the code may be sent to Gemini. The search results above were already known.

| name | pipeline |
|---|---|
| `rag_hybrid` | hybrid search (k=8) -> one model call |
| `rag_callers` | the same with `callers(hybrid)`, the current default of `ask` |
| `agent` | Sprint 5 agent, unchanged (`search` uses hybrid) |
| `routed` | Sprint 5 router, unchanged |

Model, prompts, verifier and limits as in Sprint 5. 52 answerable and 8 unanswerable questions.
Primary measure: gold coverage, paired bootstrap against `rag_hybrid`. Secondary: citation
validity, abstention, calls and tokens. Latency is not reported (the laptop is in use).

Predictions, carried over from Sprint 5's exploratory slices and now tested on new questions:
1. Reference questions (n=9): `rag_callers`, `routed` and `agent` each score higher than
   `rag_hybrid`.
2. Debugging questions (n=6): `agent` scores lower than `rag_hybrid`.
3. Multi-step questions (n=9): `agent` is not shown to beat `rag_hybrid`.
4. Outside reference questions `rag_callers` gives the same answers as `rag_hybrid` (the same
   evidence reaches the model).

The free tier allows 500 requests a day, partly used already; an interrupted run is resumed the
next day from the response cache.

### Results so far (2026-11-30)
`rag_hybrid` and `rag_callers` are complete. `agent` has one failed question (s049, the model
used up its output limit). **`routed` is incomplete** (32 of 60): the daily request quota ran
out, and one request also failed a certificate check. Its figures are not results yet.

| | rag_hybrid | rag_callers | agent |
|---|---|---|---|
| gold coverage, 52 answerable (failed counts 0) | 0.707 | **0.773** | 0.790 |
| citation validity | 0.964 | 0.968 | 0.984 |
| refused, of 8 unanswerable | 8 | 8 | 7 |
| model calls per question | 1.00 | 1.00 | 3.61 |
| input / output tokens per question | 3868 / 77 | 4030 / 80 | about 6700 / 190 |

Paired bootstrap on gold coverage against `rag_hybrid` (95%; failed question counts 0):

| slice | rag_callers | agent |
|---|---|---|
| all answerable (n=52) | **+0.065 [+0.019, +0.120]**, 6 better, 0 worse | +0.082 [-0.054, +0.214], 16 / 7 |
| reference (n=9) | **+0.378 [+0.185, +0.567]**, 6 / 0 | +0.311 [-0.078, +0.641], 6 / 1 |
| debugging (n=6) | no change | -0.167 [-0.500, +0.000], 0 / 1 |
| multi-step (n=9) | no change | +0.065 [-0.167, +0.287], 4 / 2 |

| prediction | outcome |
|---|---|
| 1. reference: callers, agent and routed above hybrid | holds for callers (shown) and agent (not shown); routed pending |
| 2. debugging: agent below hybrid | direction holds, from a single question |
| 3. multi-step: agent not shown to beat hybrid | holds |
| 4. outside reference, callers answers like hybrid | holds: only reference answers differ |

- **First change shown to improve answers**: the call sites the graph supplies raise gold
  coverage at no extra model calls.
- The agent answered u003 ("how does it analyse review sentiment?") with a cited statement that
  the project does not. That is arguably right, but the question counts as unanswerable, so it
  is scored as a failure to refuse.

**Deviation, before finishing `routed`:** after these runs the client was changed so that, in
JSON mode, a reply with no text because of the output limit is retried by the agent instead of
failing the request. Successful replies are unaffected. Finishing the runs will therefore answer
or abstain on s049 instead of reporting an error; keep the figures above (s049 counted 0) next to
the new ones.

### Final results (2026-12-01)
All four runs complete, no errors; earlier replies came from the cache. The agent's answers to the
other 59 questions are unchanged. On s049 it now abstains (no answer within its limits), which
scores 0 as the error did, so its gold coverage is as above.

| | rag_hybrid | rag_callers | agent | routed |
|---|---|---|---|---|
| gold coverage, 52 answerable | 0.707 | 0.773 | 0.790 | **0.822** |
| citation validity | 0.964 | 0.968 | 0.984 | 0.958 |
| refused, of 8 unanswerable | 8 | 8 | 7 | 8 |
| model calls per question | 1.00 | 1.00 | 3.70 | 1.38 |
| input / output tokens per question | 3868 / 77 | 4030 / 80 | 7078 / 289 | 3944 / 98 |

Paired bootstrap on gold coverage (95%; better / worse):

| slice | routed - rag_hybrid | routed - rag_callers (exploratory) |
|---|---|---|
| all answerable (n=52) | **+0.114 [+0.049, +0.189]**, 10 / 0 | +0.049 [+0.010, +0.101], 5 / 0 |
| reference (n=9) | **+0.422 [+0.204, +0.652]**, 6 / 0 | +0.044 [+0.000, +0.133], 1 / 0 |
| not reference (n=43) | +0.050 [+0.006, +0.109], 4 / 0 | +0.050 [+0.006, +0.109], 4 / 0 |
| debugging (n=6) | no change | no change |
| multi-step (n=9) | +0.083 [+0.000, +0.222], 2 / 0 | +0.083 [+0.000, +0.222], 2 / 0 |

- Prediction 1 (reference questions) holds: shown for `rag_callers` and `routed`, not for `agent`.
  Predictions 2, 3 and 4 are as in the table above.
- The router sent 7 of the 52 answerable questions to the agent; 4 of those gained coverage and
  none lost it. This is where its gain over `rag_callers` comes from, apart from one reference
  question.
- `routed` against `rag_callers` was **not planned** and rests on 5 questions. On Flask held-out
  the router was not shown to help ([sprint5_protocol.md](sprint5_protocol.md)), so the default
  stays `rag_callers`.

Reproduce (replies are reused from the local cache):
```
codeatlas eval-answers --config configs/r2a_rag_hybrid.yaml configs/r2a_rag_callers.yaml configs/r2a_agent.yaml configs/r2a_routed.yaml --results-dir results/repo2-answers
```

