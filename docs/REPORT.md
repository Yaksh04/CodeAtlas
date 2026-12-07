# CodeAtlas: results

Updated 2026-12-02. All question sets were **written by AI and have not been checked by the
team**; treat every figure as provisional until they are. "Shown" means a paired bootstrap 95%
interval excludes zero. Definitions and full tables are in the protocol files linked below.

## In short
- **Citations can be checked mechanically**, and retrieval matters for them: 0.968 of citations
  passed with retrieval against 0.547 when the model answered from memory.
- **Most added retrieval components were not shown to help.** Graph expansion, re-ranking and
  HyDE did not reliably beat plain hybrid search on both Flask question sets.
- **One graph use clearly helped:** putting call sites first for "who calls X" questions raised
  search rank on three question sets and answer coverage on a second repository, at no extra
  model calls.
- **The agent was not shown to beat one search**, and cost about 3 times the model calls. The
  spec's goal for it is not met.
- **A passing citation is not the same as a true sentence:** a model judge found 82-94% of cited
  sentences fully shown by their lines, and fewer for the agent than for one search on Flask. No
  person has checked the judge yet.
- **Incremental indexing works:** identical to a fresh build, under a second per one-file commit.
- **Tours** show large flows and miss many small ones: 4 of 10 on Flask, 4 of 5 on the second
  repository.
- **Not yet measured:** how far the judge agrees with a person, and whether people find tours
  useful.

## 1. Retrieval (Flask 3.1.3)
Development set `flask_v2` (51 answerable); held-out set `flask_heldout` (33). The spec's ladder,
each row adding one component. All rows were re-run on the final code on 2026-11-30.

| row | setup | dev MRR | dev R@10 | held-out MRR | held-out R@10 | s / question |
|---|---|---|---|---|---|---|
| 1 | fixed windows, dense | 0.647 | 0.863 | 0.663 | 0.821 | 0.02 |
| 2 | AST chunks, dense | 0.711 | 0.846 | 0.635 | 0.854 | 0.02 |
| 3 | + BM25 (hybrid) | 0.651 | 0.886 | 0.670 | 0.891 | 0.02-0.1 |
| 4 | + graph expansion | 0.648 | 0.846 | 0.670 | 0.909 | 0.02-0.1 |
| 5 | + re-ranker | 0.655 | 0.908 | 0.776 | 0.907 | 8-15 |
| 6 | + HyDE | 0.674 | 0.908 | 0.776 | 0.922 | 8-20 |
| - | hybrid + call sites first (`callers`, default) | 0.714 | 0.895 | 0.750 | 0.899 | 0.02-0.1 |

The re-run reproduced the MRR and recall figures recorded earlier in the protocol files.
Row 7, agentic retrieval, produces answers rather than a ranking; see section 2.

- Shown on development: dense over BM25, hybrid over BM25
  ([project notes](../CLAUDE.md), Sprint 2), HyDE added to hybrid (+0.091 MRR).
- Shown on held-out only: the BGE re-ranker (+0.107 MRR), at 8-15 s per question on CPU.
- **Not shown:** AST chunks over fixed windows (the order even flips between the sets), hybrid
  over dense, graph expansion on either set. HyDE's development gain did not recur on held-out.
- The graph holds the missing code but expansion cannot pick it out: choosing among neighbours
  is the failure ([sprint4_protocol.md](sprint4_protocol.md)).
- `callers`: reference-question MRR pooled over three sets +0.639 [+0.503, +0.757], n=18; no
  question worse ([callers_protocol.md](callers_protocol.md)). Every such question named the
  function exactly.

### Beyond Flask
| study | result | detail |
|---|---|---|
| Second repository, 52 questions | no system shown to differ from hybrid; dense did **not** beat BM25 as on Flask | [repo2_protocol.md](repo2_protocol.md) |
| SWE-bench Lite file localisation, 41 issues, 6 smaller projects | recall@10: hybrid 0.902, dense 0.878, BM25 0.780; hybrid over BM25 shown, over dense not | [sprint6_protocol.md](sprint6_protocol.md) |

The localisation figures cover 41 of the 300 instances and cannot be compared with leaderboards.

## 2. Answers (`gemini-3.5-flash-lite`)
**Citation checks**, Flask, 65 questions (14 unanswerable):

| | with retrieval | no retrieval |
|---|---|---|
| citation validity | 0.968 | 0.547 |
| answered, of answerable | 0.961 | 0.490 |
| refused, of unanswerable | 1.000 | 1.000 |

**Strategies**, gold coverage (share of the important code locations an answer cites):

| | one search | agent | router | re-ranked search |
|---|---|---|---|---|
| Flask, both sets (n=84) | 0.815 | 0.875 | 0.855 | 0.853 |
| Flask, multi-step (n=18) | 0.611 | 0.769 | 0.657 | 0.620 |
| model calls per question | 1.0 | about 3.2 | 1.1-1.2 | 1.0 |
| input tokens (dev / held-out) | 3714 / 3199 | 5787 / 5054 | 3730 / 2968 | 4022 / 3582 |
| median seconds, held-out | 1.1 | 3.9 | - | 9.7 |

- Agent minus one search, multi-step: +0.157 [-0.028, +0.343]. **Not shown** (spec F2).
- Router over all 84: +0.040 [+0.012, +0.075], but not on held-out alone, and mostly from call
  sites on reference questions ([sprint5_protocol.md](sprint5_protocol.md)).

**Second repository** (52 answerable, 8 unanswerable):

| | one search | + call sites first (default) | agent | router |
|---|---|---|---|---|
| gold coverage | 0.707 | 0.773 | 0.790 | **0.822** |
| difference from one search | | +0.065 [+0.019, +0.120] | +0.082 [-0.054, +0.214] | +0.114 [+0.049, +0.189] |
| citation validity | 0.964 | 0.968 | 0.984 | 0.958 |
| refused, of 8 unanswerable | 8 | 8 | 7 | 8 |
| model calls per question | 1.0 | 1.0 | 3.7 | 1.4 |

One agent question ends without an answer and counts as 0. The router also scored above the
default (+0.049 [+0.010, +0.101]), a comparison that was not planned and rests on 5 questions; it
was not shown to help on Flask held-out, so the default is unchanged
([repo2_protocol.md](repo2_protocol.md)).

**Faithfulness**: share of cited sentences the judge labels fully shown by their lines (the rest
are almost all "partly"; 2 of 835 "unsupported").

| | one search | + call sites first | agent | router |
|---|---|---|---|---|
| second repository | 0.911 | 0.923 | 0.854 | 0.850 |
| Flask development | 0.922 | - | 0.823 | - |
| Flask held-out | 0.936 | - | 0.866 | - |

- Agent minus one search, per answer, both repositories: -0.095 [-0.161, -0.030], n=122. Shown on
  Flask (-0.108 [-0.182, -0.037]), not on the second repository alone. We had predicted no
  difference. The agent writes longer answers, with more supported sentences **and** more that go
  beyond their lines (exploratory).
- Control: shown the wrong code, the judge answered "unsupported" for 57 of 60 sentences and
  "supported" for 2.
- The judge is the model that wrote the answers. These are its opinions until a person has labelled
  the 40-sentence sample ([faithfulness_protocol.md](faithfulness_protocol.md)).

## 3. Code graph
Precision on 100 sampled edges (labelled by AI, not yet checked by a person): resolved calls
40/40, base classes 10/10, ambiguous calls 23/30 overall but **10/20 in library code**. Recall is
not measured. Calls decided while the program runs are missed.

## 4. Incremental indexing (Flask, 20 commits)
Updates were identical to fresh builds in all 20 cases and in a chain of 20. Indexing plus
embedding: 68.32 s from scratch, 0.76 s per update (median); one-file commits 0.63 s median,
0.80 s worst.

## 5. Onboarding tours
| | Flask (10 flows) | second repository (5 flows) |
|---|---|---|
| flows recovered: tour / breadth-first comparison | 4 / 4 | 4 / 3 |
| mean step recall: tour / comparison | 0.38 / 0.31 | 0.77 / 0.53 |
| flow definitions shown: tour / list of central functions | 0.45 / 0.13 | 0.80 / 0.44 |
| walkthrough steps passing the citation check | 40 / 40 | 66 / 66 |

**Model wording** (optional): the first run lost 12 of 44 sentences on Flask and 35 of 69 on the
second repository, all because the model wrote citations as `[path lines 1-9]`. After the request
was made explicit (the checker unchanged), none were rejected and all 106 steps were reworded;
the judge found 44 of 48 and 64 of 74 kept sentences fully shown by their lines.

Misses come from showing only 8 walkthroughs (8 of 10 Flask flows would be recovered if every
entry point had one; looked at after the run) and from dynamic calls. The flows were written by
the same AI that wrote the generator. [sprint8_protocol.md](sprint8_protocol.md)

## 6. Against the spec's "done when"
| feature | criterion | state |
|---|---|---|
| F1 graph + hybrid | beats dense-only | **not met** |
| | exact function name at rank 1 | met |
| F2 agent | beats one search on multi-step | **not met** |
| | latency target set by the team | **not set** |
| F3 incremental | one-file commit in seconds; equals full re-index | met locally |
| | consistency test in CI | written; not yet run on GitHub |
| F4 citations | validity reported, above a team target | reported; target **not set** |
| F5 evaluation | one command per ablation | met |
| | faithfulness: judge and hand-checked sample | judge run; **sample not labelled** |
| | 100-200 questions checked by the team | **not yet** |
| F6 tours | renders end to end, citations pass | met |
| | rated useful by new users | **not yet** |

Targets the team could adopt, chosen after seeing the measurements and so not independent tests:
citation validity at least 0.95; median answer time at most 3 s for one search and 10 s for the
agent, on the free model tier.

## 7. Limits
- Questions, tour flows and edge labels are AI-written; one author, who also wrote the system.
- Two small-to-medium Python repositories for questions; Flask is well known to the model.
- Small samples: 9-18 questions in the interesting slices; many comparisons, so some intervals
  will exclude zero by chance.
- A passing citation shows that lines exist, were seen and contain a named symbol, not that the
  sentence is true.
- Latency is from one laptop CPU.
- The faithfulness judge is the answering model and is unchecked.
- The held-out set has been used for retrieval and for the agent, and re-run to check
  reproduction; new choices need new questions.

## 8. Remaining work
| task | who | command or file |
|---|---|---|
| Label the 40 faithfulness sentences, report agreement | a person | `results/review/faithfulness.md`; [faithfulness_protocol.md](faithfulness_protocol.md) |
| Check questions and edge labels | teammates | `codeatlas review` |
| Write 5-10 flows by hand, rerun coverage | a teammate who has not seen a tour | `codeatlas eval-tour` |
| User test of tours | classmates | [user_test.md](user_test.md) |
| Set targets; decide on the re-ranker | team | section 6; sprint4_protocol.md |
| Commit, push, watch the GitHub workflows | team | |

The full list with times and hand-in steps is [team_checklist.md](team_checklist.md).

## 9. Reproducing
```
codeatlas eval --config configs/row1_dense_fixed.yaml configs/row2_dense_ast.yaml configs/row3_hybrid_ast.yaml configs/row4_graph.yaml configs/row5_rerank.yaml configs/row6_hyde.yaml configs/callers_hybrid.yaml
codeatlas eval --config <the same> --dataset datasets/flask_heldout.jsonl
codeatlas eval-tour --flows datasets/flask_flows.jsonl datasets/steam_flows.jsonl
codeatlas eval-graph --labels datasets/flask_edge_labels.jsonl
codeatlas eval-faithfulness --answers <answer run folder> --repo <url> --rev <commit> --sample 40
codeatlas eval-faithfulness --control <judged folder>
```
Answer runs, the judge and HyDE call Gemini unless the replies are already in the local cache, which is not
part of the repository; each protocol file lists its commands.
