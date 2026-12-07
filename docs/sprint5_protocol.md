# Sprint 5 experiment protocol: agent and router

Written on 2026-11-30 **before** the agent, the router or the new metric were implemented.

## Question
Does letting the model explore the repository with tools answer questions better than one
retrieval pass, especially multi-step ones, and what does it cost?

## Systems
| name | pipeline |
|---|---|
| `rag_hybrid` | static: hybrid retrieval (k=8) -> one model call (Sprint 3 system) |
| `rag_rerank` | static: hybrid + BGE re-ranker (30 candidates) -> one call |
| `agent` | the model chooses tools; at most 8 tool calls; `search` uses hybrid |
| `routed` | rule-based router: definition and explain -> `rag_hybrid`; references -> call sites from the graph, one call; flow and history -> `agent` |

All use `gemini-3.5-flash-lite`, temperature 0, the same citation verifier and abstention rules.

## Datasets
- `flask_answers.jsonl` (51 answerable, 14 unanswerable)
- `flask_heldout.jsonl` (33 answerable). Used once before, for retrieval; nothing in the agent
  or router is chosen using it.

## Metrics
- **Primary: gold coverage** = share of a question's gold spans overlapped by at least one
  passing citation (0 when the answer is withheld). New in this sprint: multi-step questions
  have several gold spans, so "cited any gold" cannot separate half an answer from a whole one.
- Primary slice: multi-hop questions (10 + 8 = 18). Also all answerable questions.
- Secondary: cited_gold, citation validity, abstention accuracy, tool calls, model calls,
  input/output tokens, latency.
- Paired bootstrap (95%) against `rag_hybrid`. "Shown" only if the interval excludes zero.

## Routing accuracy
`router_questions.jsonl` (50, written before the router rules) and, as a second check, the
categories of the Flask questions mapped to routes. Both were written by the same author as the
rules, so the figures are optimistic. Rules are not edited after the first measurement; any
change is a deviation.

## Rules
- Prompts may be adjusted before the evaluation only to fix mechanical failures (invalid JSON,
  wrong tool names), found with questions that are in no dataset.
- Spec F2 is met only if `agent` beats single-shot on multi-hop with an interval excluding zero.
- Negative results are results.

## Deviations
1. Before the evaluation, a smoke test (questions in no dataset) showed the model calling
   `read_lines(path=...)`; `path` is now accepted as an alias of `file` (a mechanical fix the
   rules above allow).
2. In the first dev run, 8 of the agent's 65 questions stopped with
   `finishReason=MALFORMED_FUNCTION_CALL` (the model attempted a native function call; none is
   declared). The client treated this as a failed request, so the runner dropped the question.
   **Fixed after seeing the dev run:** in JSON mode it is now an empty reply, which the agent
   loop counts as a bad reply and retries within its existing limit. No agent question from the
   held-out set had been answered. The dev runs were repeated; the first run stays reported
   below.
3. The held-out run hit the free tier's limit of 500 model requests per day after 5 `rag_hybrid`
   and 6 `routed` questions. Those partial figures are not results. No rule or prompt was changed
   because of them; after the quota reset the run was completed, reusing those cached replies.

## Routing accuracy (first measurement, rules unchanged since)
| questions | correct |
|---|---|
| `router_questions.jsonl` | 50/50 |
| `flask_v2` categories mapped to routes | 41/51 (0.804) |
| `flask_heldout` categories mapped to routes | 22/33 (0.667) |

Most misses are multi-step questions sent to `explain` (on held-out, 1 of 11 multi-step
questions reached the agent). As noted above, the rules' author also wrote the questions, so
these figures are optimistic.

## Final results (2026-11-30)
All four systems completed both sets with no errors. **Spec F2 is not met:** the agent's gain on
multi-step questions does not exclude zero, pooled or on either set.

### Primary comparison: both sets pooled
Gold coverage, paired bootstrap (95%) against `rag_hybrid`. `*` = interval excludes zero.

| system | all answerable (n=84) | difference | multi-hop (n=18) | difference |
|---|---|---|---|---|
| rag_hybrid | 0.815 | | 0.611 | |
| agent | 0.875 | +0.060 [-0.028, +0.147] | 0.769 | +0.157 [-0.028, +0.343] |
| routed | 0.855 | +0.040 [+0.012, +0.075] * | 0.657 | +0.046 [+0.000, +0.120] |
| rag_rerank | 0.853 | +0.038 [-0.028, +0.109] | 0.620 | +0.009 [-0.148, +0.185] |

### By set
| gold coverage | rag_hybrid | agent | routed | rag_rerank |
|---|---|---|---|---|
| dev, 51 answerable | 0.807 | 0.902 | 0.853 | 0.843 |
| dev, 10 multi-hop | 0.533 | 0.783 | 0.617 | 0.517 |
| held-out, 33 | 0.828 | 0.833 | 0.859 | 0.869 |
| held-out, 8 multi-hop | 0.708 | 0.750 | 0.708 | 0.750 |

| difference from rag_hybrid | agent | routed | rag_rerank |
|---|---|---|---|
| dev, all | +0.095 [-0.016, +0.206] | +0.046 [+0.007, +0.098] * | +0.036 [-0.062, +0.137] |
| dev, multi-hop | +0.250 [-0.017, +0.500] | +0.083 [+0.000, +0.200] | -0.017 [-0.283, +0.283] |
| held-out, all | +0.005 [-0.126, +0.131] | +0.030 [+0.000, +0.076] | +0.040 [-0.030, +0.121] |
| held-out, multi-hop | +0.042 [-0.188, +0.250] | +0.000 [+0.000, +0.000] | +0.042 [+0.000, +0.125] |

### Secondary metrics (dev / held-out)
| | rag_hybrid | agent | routed | rag_rerank |
|---|---|---|---|---|
| citation validity | 0.968 / 0.973 | 0.981 / 0.974 | 0.968 / 0.975 | 0.992 / 1.000 |
| answered, of answerable | 0.961 / 0.970 | 1.000 / 0.909 | 0.961 / 0.970 | 0.961 / 1.000 |
| refused, of 14 unanswerable (dev) | 1.000 | 1.000 | 1.000 | 1.000 |
| model calls per question | 1.00 / 1.00 | 3.26 / 3.21 | 1.20 / 1.06 | 1.00 / 1.00 |
| tool calls per question | 0 / 0 | 2.14 / 2.09 | 0.26 / 0.21 | 0 / 0 |
| input tokens per question | 3714 / 3199 | 5787 / 5054 | 3730 / 2968 | 4022 / 3582 |
| output tokens per question | 89 / 88 | 196 / 232 | 97 / 97 | 76 / 82 |
| median seconds, held-out uncached questions | 1.1 | 3.9 | not comparable (4 uncached) | 9.7 |

### Reading
- **The agent is not shown to be better.** Its large dev gain on multi-step questions (+0.25) was
  much smaller on held-out (+0.04). It costs about 3 times the model calls, 1.6 times the input
  tokens and more than 3 times the seconds. The dev agent figure also follows a fix made after
  seeing dev (deviation 2); held-out does not have that problem.
- **Routed: a small gain, weakly supported.** The pooled interval excludes zero (6 of 84 questions
  better, none worse), but held-out alone does not. Four of the six are reference questions
  answered from graph call sites; the other two are dev flow questions sent to the agent. This
  says more about call sites for "who calls X" than about routing in general.
- The router sent only 4 of the 18 multi-hop questions to the agent, so `routed` could not pick
  up most of what the agent did there.
- **The agent explores little:** 2.1 tool calls on average, never the limit of 8.
- Held-out agent refusals: h001 gave up after three empty replies (the cause in deviation 2; the
  fix reduces it but does not remove it), h019 reported insufficient evidence, and h020 cited
  `src/sansio/app.py` (folder `flask/` missing), which the verifier rejected.
- History questions cannot be answered well: `git_log` output is not citable, because citations
  point at file lines. No dataset question tests this; a fix belongs with Sprint 6.

### Exploratory (not planned; chosen after seeing results)
Pooled by category, against `rag_hybrid`. These are ideas to test on new questions, not findings.

| slice | system | difference | better / worse |
|---|---|---|---|
| reference (n=9) | agent | +0.315 [+0.111, +0.537] | 5 / 0 |
| reference (n=9) | routed | +0.278 [+0.056, +0.500] | 4 / 0 |
| debugging (n=6) | agent | -0.333 [-0.667, -0.083] | 0 / 3 |

## First dev run, before the fix in deviation 2
The agent had 8 failed questions, so it is shown two ways. The repeat reused the cached replies
and reproduced every other answer exactly.

| | rag_hybrid | rag_rerank | routed | agent, failures count 0 | agent, 57 completed only |
|---|---|---|---|---|---|
| gold coverage, 51 answerable | 0.807 | 0.843 | 0.853 | 0.761 | 0.903 (n=43) |
| gold coverage, 10 multi-hop | 0.533 | 0.517 | 0.617 | 0.433 | 0.722 (n=6) |

| difference from rag_hybrid | all answerable | multi-hop |
|---|---|---|
| agent, failures count 0 | -0.046 [-0.150, +0.059] | -0.100 [-0.367, +0.183] |
| agent, completed only | +0.016 [-0.093, +0.124] | +0.111 [-0.222, +0.417] |

The completed-only column drops exactly the questions the agent failed on, so it flatters the
agent; on the same 43 questions `rag_hybrid` scores 0.888 and `routed` 0.934. Median seconds in
that run: agent 3.6, `rag_rerank` 9.3.

## To reproduce
```
codeatlas eval-answers --config configs/s5_rag_hybrid.yaml configs/s5_agent.yaml configs/s5_routed.yaml configs/s5_rag_rerank.yaml --results-dir results/s5-dev
codeatlas eval-answers --config configs/s5_rag_hybrid.yaml configs/s5_agent.yaml configs/s5_routed.yaml configs/s5_rag_rerank.yaml --dataset datasets/flask_heldout.jsonl --results-dir results/s5-heldout
```
With the response cache this repeats the same answers; from an empty cache it needs more than one
day of the free tier's quota.
