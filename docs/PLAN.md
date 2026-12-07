# CodeAtlas — engineering plan

[SPEC.md](SPEC.md) is authoritative; this file records how we sequence it and what we decided.

## Sprints (~1.5 weeks each)
| # | Name | Ends with | Ablation rows |
|---|---|---|---|
| 1 | Parse, chunk, search lexically, measure | AST + fixed chunkers, BM25, eval harness, Flask seed set | BM25 on ast / fixed |
| 2 | Dense, baseline, hybrid | Embedder interface, FAISS, RRF, LLM cache skeleton, ~50 questions | 1 fixed+dense, 2 AST+dense, 3 +BM25 hybrid, no-retrieval control |
| 3 | Graph + verified answers (**MVP gate**) | graph construction (defines/imports/inherits/calls + confidence), citation verifier, `codeatlas ask` | citation validity, abstention |
| 4 | Structure-aware retrieval | graph expansion (depth/edge-type configurable), `tests` edges, reranker, HyDE | 4 graph, 5 rerank, 6 HyDE |
| 5 | Agent + router | six tools, 8-call budget, trace, rule-based router, thin API | 7 agent, G routed |
| 6 | Commit-aware indexing | incremental updater, commits table, `git_log`, consistency test, SWE-bench Lite localization | re-index time |
| 7 | API + UI | FastAPI/SSE, Monaco citations, React Flow graph from real provenance | — |
| 8 | Tours + final eval | entry points, clusters, reading order, write-up | full ablation table |

Gates: **A** after Sprint 3 (end-to-end slice works, citation validity reported); **B** after
Sprint 4 (every retrieval claim has a number). Agent and tours start only after their gate. If time
runs short, cut tours before cutting eval.

## Why the MVP is drawn where it is
- Hybrid (BM25 + dense + RRF) is in: cheap, the spec's "exact name at rank 1" needs it, and it is a ladder rung.
- Citation verification is in: the MVP ends in an LLM answer; unverified citations would make it untrustworthy, and the mechanical checks are deterministic.
- Graph *construction* is in (freezes the contracts, highest risk); graph *expansion* is not, so its effect is measured against a hybrid baseline as its own row.
- Reranker, HyDE, agent, router, incremental indexing, UI, tours: measured or built after the gate.

## Decisions taken (defaults; change via PR)
1. Target repo: **pallets/flask @ 3.1.3** (`22d924701a6a…`). FastAPI later as a harder case; add one obscure repo to control for training-data contamination. **Open.**
2. Package layout `src/codeatlas/{core,ingest,index,retrieve,eval,…}` (spec's top-level dirs would install as generic names like `index`, `api`).
3. Chunk id = `repo:path:qualified_name#ordinal[.pPART]`; no line numbers or commit, so edits keep identity and only `content_hash` moves.
4. Gold labels = `(file, start, end)` spans; a chunk hits when it overlaps (same file, ranges intersect).
5. Text source = git object DB at a pinned SHA. Data dir outside OneDrive.
6. SQLite is the durable store; search structures are rebuilt from it. One index per (repo, commit, chunker).
7. Pydantic v2 for contracts.
8. Class chunk = class header only (up to the first method); methods are their own chunks. Functions nested in functions belong to their parent. Definitions inside `if`/`try`/`with` at module or class scope are found.
9. BM25 is hand-written (~40 lines, Lucene-style IDF) instead of `rank_bm25`: it is the baseline, so it should be readable and testable.
10. Test files are indexed with `is_test`; `include_tests` is a retriever option (default true until the eval says otherwise).
11. Question taxonomy fixed in `core.models.QuestionCategory`.
12. tree-sitter pinned to 0.25.2 (0.26.0 memory-corruption bug; see CLAUDE.md).
13. Primary embedding model `BAAI/bge-small-en-v1.5` at a pinned revision, chosen before any dense
    results; CPU only; `trust_remote_code=False`. Embedded text = path + qualified name + content.
14. Vector search is exact (`IndexFlatIP`), rebuilt in memory from a (model, text hash) cache.
15. Fusion is RRF (k=60, 50 candidates per source); ties go to the earlier-listed source (BM25).
16. Hybrid pins exact-name matches only when the whole query is a name. Added after the Sprint 2
    acceptance test caught `Scaffold.route` ranking second; it changed no aggregate score.
17. `flask_seed.jsonl` is frozen; new questions go in `flask_v2.jsonl` (superset).
18. LLM: `gemini-3.5-flash-lite` (pinned name, REST `generateContent`, temperature 0), cached by
    prompt. Chosen for availability; the larger Flash models were returning 503.
19. Call resolution is name-based. Unknown receivers become `ambiguous` only with <= 5 candidate
    methods and never for names builtin types also have; builtins produce no edge.
20. A citation passes if file and range exist, it overlaps shown evidence, and (when the sentence
    names code) one named symbol is in the lines or in an enclosing definition's name.
21. Unsupported sentences are marked `[unverified]`; if no sentence has a passing citation the
    answer is replaced by an abstention.

22. Graph expansion gives neighbours a fixed number of places; it never mixes scores.
23. Default retriever stays plain hybrid after Sprint 4 (see sprint4_protocol.md, deviation 1).
24. The agent is a hand-written loop over JSON replies (no framework, no native function
    calling), at most 8 tool calls; only lines a tool showed may be cited.
25. The router is ordered regular expressions, each decision naming its rule: history and flow ->
    agent, references -> graph call sites and one call, definition and explain -> one retrieval
    pass.
26. `ask` keeps one retrieval pass (`--mode rag`) as the default: the agent was not shown to be
    better and costs about 3 times the model calls (see sprint5_protocol.md).
27. `ask` uses `callers(hybrid)`: on "who calls X" questions the graph's call sites come first
    (decision rule met, see callers_protocol.md). Evaluation configs are unchanged.
28. An update re-parses only changed files and rebuilds the graph from stored extractions, so it
    equals a fresh build by construction; blame is redone for files any new commit touched, and
    for all files if the old commit is not an ancestor.
29. History is read with `git blame` and `git log`: author names, dates and messages, never
    e-mail addresses. The agent's `line_history` tool is off in evaluation configs.
30. The web server serves one person on one machine: loopback only, local `Host` names only,
    JSON requests only, and it reads existing indexes; it never clones or indexes.
31. The web page is a static Next.js export served by `codeatlas serve`; the code editor's files
    are served locally, so the page contacts no other host. `node_modules` stays outside the
    checkout (`scripts/web.py`).
32. Faithfulness is judged per cited sentence by a model, and a figure is quotable only with
    agreement against a person's labels. **New metric: needs team review.**
33. A tour is built without a model; `tour --narrate` may reword it, and a sentence is used only
    if its citation passes. The web page never asks a model to write a tour.
34. Walkthroughs follow `resolved` calls only. At most 8, chosen by reach (rules fixed in
    sprint8_protocol.md before the first run and not tuned afterwards).
35. A tour is cached as `tour.json` beside its index (the spec suggests a SQLite table); the
    prompt cache means only changed parts cost a model call. Grouping uses networkx's Louvain.
36. Search filters (`path`, `kind`, `tests`) remove results after ranking. The agent has them in
    `ask` and the web page, not in evaluation configs.
37. In JSON mode a reply with no text because of the output limit is an unusable reply that the
    agent retries, like an attempted function call.

## Sprint 8 status
| Item | Status |
|---|---|
| Architecture map, entry points, walkthroughs, reading order | done (`codeatlas tour`, web page) |
| Every walkthrough step cited and checked, with a code snippet | done: 106 of 106 steps passed on two repositories |
| Cached per commit; only changed parts re-narrated | done; tested with a stand-in model |
| Tour flow coverage (`eval-tour`) | Flask 4 of 10 flows, second repository 4 of 5; flows AI-written |
| Model wording (`--narrate`) | run on both repositories; all 106 steps reworded with passing citations after a prompt fix |
| User test | [user_test.md](user_test.md), **not run** |
| Final evaluation and write-up | [REPORT.md](REPORT.md); faithfulness judged ([protocol](faithfulness_protocol.md)), human sample pending |

## Sprint 7 status
| Item | Status |
|---|---|
| FastAPI service with server-sent events | done (`codeatlas serve`) |
| Answer with clickable, highlighted citations (Monaco) | done |
| Exploration trace, live, collapsible | done |
| Code graph from stored edges (React Flow) | done; retrieval provenance is listed in the trace |
| Tests | server and page logic tested; page checked in headless Edge (desktop, phone, dark) |
| CI for the page, evaluation on pull requests | written, **never run on GitHub** |

## Spec check (2026-12-02, after Sprint 8)
| Spec item | State |
|---|---|
| F1: hybrid + graph beats dense-only | **not met** (measured) |
| F1: exact name at rank 1 | met |
| F2: agent beats single-shot on multi-step | **not met** (not shown on Flask or the second repository) |
| F2: `search(query, filters)` | done; filters are unmeasured |
| F2, F4: team targets for latency and citation validity | **not set** (suggestion in REPORT.md) |
| F3: incremental equals full; one-file commit in seconds | met locally; **never run on GitHub** |
| F4: failed citations dropped or repaired; exact or fuzzy match | met as written (dropped; exact) |
| F5: faithfulness (judge and hand-checked sample) | judge run on 8 answer runs (82-94% supported); **sample not labelled** |
| F5: 100-200 questions checked by the team | 136 answerable on two repositories, written by AI, **not checked** (`codeatlas review`) |
| F6: tour renders end to end, citations pass | met |
| F6: user test | **not run** |
| F6: hand-written flow check set | AI-written; **a person's set needed** |
| Diagrams | [ARCHITECTURE.md](ARCHITECTURE.md) (the spec's own did not survive export) |


## Sprint 6 status
| Item | Status |
|---|---|
| Incremental updater, commits table, last-modified commit and author per chunk | done |
| Full build equals incremental updates | shown on Flask (20 commits and a chain); test in the suite |
| One-file commit in seconds | 0.63 s median with embedding (from scratch: about 68 s) |
| History for the agent | `line_history` tool; tried on one question, not evaluated |
| GitHub Actions index job | written, **never run** |
| SWE-bench Lite localisation | 41 instances, 6 smallest repos: hybrid recall@10 0.902, BM25 0.780 |

## Sprint 5 status
| Item | Status |
|---|---|
| Agent, six tools, trace, router, `ask --mode`, `eval-router` | done |
| Dev and held-out comparison | done: [sprint5_protocol.md](sprint5_protocol.md) |
| Spec F2: agent beats single-shot on multi-step | **not met** (0.769 vs 0.611, +0.157 [-0.028, +0.343], n=18) |
| Thin API endpoint | done in Sprint 7 |

## Gate B, after Sprint 4
| Criterion | Status |
|---|---|
| Every retrieval claim has a number | met: [sprint4_protocol.md](sprint4_protocol.md) |
| Spec F1: hybrid + graph beats dense-only | **not met** (dev MRR 0.648 vs 0.711, R@10 equal 0.846) |
| Any added component reliably better than hybrid | none shown on both datasets |
| Open decision | enable the BGE re-ranker despite 8-15 s per question? |

## MVP gate (A), after Sprint 3
| Criterion | Status |
|---|---|
| End-to-end slice works | met (`codeatlas ask`) |
| Edge precision on >= 50 hand-labelled edges | 100 edges; labelled by AI, human check pending |
| Citation validity reported | 0.968 with retrieval, 0.547 without |

## Open items / known limits
- `Recall@k` ignores how much text is returned: the top 10 fixed windows hold ~350 lines against
  ~250 for AST chunks. In a one-off check at an equal 200-line budget, dense and hybrid were about
  level across chunkers, while BM25 still favoured fixed windows at 400 lines. Decide whether to add
  a budgeted-recall metric (needs a reviewed PR). A coverage-based overlap rule would be biased
  toward AST chunks, because gold spans are whole definitions.
- Verifier limits seen in the Sprint 3 run (change only via reviewed PR, then re-measure):
  each citation of a multi-citation sentence must itself contain a named symbol, which rejected
  relevant lines; `[path line 12]` is not parsed, which turned one correct answer into a refusal.
- Faithfulness (is the sentence true?) has only a model's opinion: the judge is the answering
  model, it accepted 2 of 60 deliberately wrong pairs, and a person must label the sample.
- Ambiguous `calls` edges in library code were right 10 of 20 times. Candidate fixes (measure
  each, then label a new edge sample): use parameter annotations such as `app: Flask` to pick
  the receiver class; drop self-edges when the receiver is a different object.
- Graph expansion: the missing code is reachable but poorly selected. Untried ideas: choose
  neighbours by embedding similarity to the question; expand only for questions the router
  marks as multi-step; let the agent follow edges itself (Sprint 5).
- Re-ranker speed: untried GPU, fewer or shorter candidates.
- `flask_heldout.jsonl` has now been used twice (retrieval, Sprint 4; agent, Sprint 5).
  Confirming further choices needs new questions.
- Agent: it stops after about 2 of its 8 tool calls. Router: most multi-step questions are routed to
  `explain`. Measure any change on new questions. To test next: graph call sites for reference
  questions looked better on both sets (exploratory, n=9).
- Model quota: the free tier allows 500 requests per day, less than one full Sprint 5 comparison
  from an empty cache.
- Second repository (`Yaksh04/steam-game-success-predictor` @
  `3220f6b776c40694a9bde8a5d1db3c34f77392b5`, written by a team member, 29 Python files; its
  owner agreed to send code to the model): 60 AI-written questions not reviewed by the author.
  The router scored highest there (unplanned comparison with the default; test on new questions
  before changing the default). Results in [repo2_protocol.md](repo2_protocol.md). Indexing it
  exposed a Flask-shaped assumption (imports of a `src` package never resolved; fixed, Flask
  graph identical). Notebooks and Markdown reports are not indexed.
- Tours: the limit of 8 walkthroughs and dynamic calls hide flows (see sprint8_protocol.md for
  causes and untried ideas). Test any change on flows written by a person.
- Search filters and `line_history` are unmeasured.
- No history questions exist, so `line_history` is unmeasured; commit facts in answers are not
  verified.
- Compare embedding models fairly: the code-trained model reads 128 tokens by default and truncated
  658 of 997 chunks.
- The Flask question sets (seed 33, v2 53, answers 65 with 14 unanswerable) were drafted by Claude and must be reviewed by a
  teammate before results are quoted. Line numbers are resolved mechanically (`scripts/build_flask_seed.py`).
- The gold format has no "any of these spans" grouping. q002 (`stream_with_context`) has two `@overload`
  stubs plus the implementation; all three are valid definitions but only the implementation is labelled, so
  BM25 (correctly) ranks the stubs 1-2 and scores a miss at rank 1. Add an any-of group in a reviewed PR.
- A module block drops the non-definition lines of a compound statement that contains a definition
  (e.g. `import x` inside `try:` next to a fallback `def`). Rare; revisit if the eval shows it matters.
- Class-level statements that appear *after* the first method are not part of any chunk.
