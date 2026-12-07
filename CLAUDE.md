# CodeAtlas — instructions for Claude Code

Source of truth: [docs/SPEC.md](docs/SPEC.md). Sprint plan and recorded decisions: [docs/PLAN.md](docs/PLAN.md).

## What this is
A structure-aware, agentic "chat with a codebase" system, and equally a **research harness**: the
goal is to measure which retrieval strategy (lexical, dense, hybrid, AST, graph expansion,
reranking, agent) works for which kind of code question. Do not architect the eval so that the
proposed system wins automatically; negative results are results.

## Current status (updated 2026-12-02)
**All eight sprints built and all planned model runs done.** Final write-up:
[docs/REPORT.md](docs/REPORT.md); roadmap and spec check: [docs/PLAN.md](docs/PLAN.md). Pending,
all needing people: review of AI-written questions, flows and edge labels (`codeatlas review`),
labelling the faithfulness sample, the tour user test, team targets. No GitHub workflow has run
on GitHub (their steps pass locally).

Faithfulness ([docs/faithfulness_protocol.md](docs/faithfulness_protocol.md), judge = answering
model, unchecked by a person): 82-94% of cited sentences "supported"; the agent is **less** often
supported than one search (pooled -0.095 [-0.161, -0.030]); the judge rejected 57 of 60 wrong
pairs. Router on the second repository: gold coverage 0.822 (one search 0.707, default 0.773);
its lead over the default was not planned and rests on 5 questions. Tour narration prompt is
version 2 (version 1 got citations the checker does not read: 47 sentences lost).

Sprint 8 ([docs/sprint8_protocol.md](docs/sprint8_protocol.md)): `codeatlas tour` (groups of
files, entry points, walkthroughs, reading list; no model needed) and the web "Tour the code"
view. All 106 steps pass the citation check. Flow coverage: Flask 4/10, second repository 4/5
(AI-written flows). Also added: search filters, `review` sheets.

Sprint 7: `codeatlas serve` (FastAPI, server-sent events) and the page in `web/` (Next.js static
export, Monaco, React Flow). Added `eval-faithfulness` (new metric, needs team review).
Answers on the second repository: `callers(hybrid)` raises gold coverage 0.707 -> 0.773,
+0.065 [+0.019, +0.120], all from reference questions, no extra model calls; the agent is not
shown to differ (+0.082 [-0.054, +0.214]) at 3.6 calls per question.

Sprint 6 ([docs/sprint6_protocol.md](docs/sprint6_protocol.md)): `index --from <old commit>`,
commits table, blame per chunk, `line_history` agent tool (unmeasured), SWE-bench Lite file
localisation. Flask, 20 commits: updates identical to fresh builds, 0.76 s against about 68 s
including embedding. Localisation, 41 instances: hybrid recall@10 0.902, dense 0.878, BM25 0.780
(hybrid over BM25 shown; over dense not).

Second repository ([docs/repo2_protocol.md](docs/repo2_protocol.md), 52 answerable questions):
no retriever shown to differ from hybrid; dense did **not** beat BM25 as it had on Flask.
Improvement ([docs/callers_protocol.md](docs/callers_protocol.md)): `callers(hybrid)` puts graph
call sites first on "who calls X" questions; reference MRR rose on all three question sets
(pooled +0.639 [+0.503, +0.757], n=18), nothing else changed. It is now `ask`'s default.

Sprint 5 (protocol and results in [docs/sprint5_protocol.md](docs/sprint5_protocol.md)):
hand-written agent loop, six tools, 8-call budget, rule-based router, metric `gold_coverage`.
Pooled dev + held-out against plain hybrid: agent on multi-hop 0.769 vs 0.611, +0.157
[-0.028, +0.343], n=18, so **spec F2 is not met** (+0.04 on held-out alone), at about 3x the model
calls. Routed +0.040 [+0.012, +0.075] on all 84, but not on held-out alone, and mostly from graph
call sites on reference questions. `ask` still defaults to one retrieval pass.

Sprint 4 (protocol and results in [docs/sprint4_protocol.md](docs/sprint4_protocol.md)): graph
expansion (`graph` retriever), `tests` edges, cross-encoder `rerank` retriever, HyDE source in
`hybrid`, paired bootstrap in comparisons, `flask_heldout.jsonl` (33 questions, used once).
**No component was reliably better than plain hybrid** on both datasets: HyDE won on dev only,
the BGE re-ranker on held-out only (and costs 8-15 s per question on CPU), graph expansion on
neither. The default stays hybrid.

Sprint 1: Tree-sitter extractor, AST + fixed-window chunkers, git object-DB reader, SQLite store,
identifier-aware BM25, eval harness, 33-question Flask seed set.

Sprint 2: `Embedder` interface (bge-small default, pinned revision), embedding cache, FAISS exact
search, RRF hybrid with bare-name pinning, `Retriever` factory for `bm25|dense|hybrid`, multi-config
ablation table, `flask_v2.jsonl` (53 questions), LLM interface + prompt cache.

Sprint 3: reference extraction + code graph (`defines|imports|calls|inherits`, with confidence) in
SQLite, citation parser + mechanical verifier, `Answerer` (drops failed citations, marks
`[unverified]`, abstains), Gemini REST client, `ask` / `graph` / `eval-answers` / `eval-graph`,
`flask_answers.jsonl` (65 questions, 14 unanswerable), 100 hand-checked edges.

Graph precision (sample seed 1, labelled by AI, needs human spot-check): calls resolved 40/40,
inherits 10/10, calls ambiguous 23/30 overall but only **10/20 in `src/`**.

Answers on `gemini-3.5-flash-lite`, 65 questions:
| | hybrid retrieval | no retrieval (control) |
|---|---|---|
| citation validity | 0.968 (154) | 0.547 (106) |
| answered, of 51 answerable | 0.961 | 0.490 |
| refused, of 14 unanswerable | 1.000 | 1.000 |
| answerable with a passing citation on gold | 0.902 | 0.157 |

Validity means the citation points at real, shown lines holding a named symbol; it does **not**
mean the sentence is true (see faithfulness above).

Ablation on Flask 3.1.3, `flask_v2`, 51 answerable questions:
| setup | MRR | R@1 | R@10 |
|---|---|---|---|
| row 1: fixed + dense | 0.647 | 0.399 | 0.863 |
| row 2: AST + dense | 0.711 | 0.562 | 0.846 |
| row 3: AST + hybrid | 0.651 | 0.444 | 0.886 |
| BM25 fixed | 0.480 | 0.261 | 0.879 |
| BM25 AST | 0.544 | 0.350 | 0.801 |
| fixed + hybrid (control) | 0.628 | 0.418 | 0.902 |
| AST + code-trained model | 0.610 | 0.408 | 0.755 |

What the numbers support (paired bootstrap on MRR, 95%): dense > BM25 on AST chunks; hybrid >
BM25; bge-small > the code model (which truncates 658/997 chunks, so not a fair verdict). NOT
established: AST > fixed windows, or hybrid vs dense. "Who calls X" questions are weak for dense
and hybrid.

Open items: questions (all AI-written) and edge labels need teammate review; metric options (stricter overlap,
context-size budget, "any-of" gold groups) via reviewed PR; verifier is strict per citation on
multi-citation sentences and ignores `[path line N]`; a person's faithfulness labels; CI never
run on GitHub.

## Layout (`src/codeatlas/`)
| package | role | status |
|---|---|---|
| `core` | shared contracts (`models.py`), ids/hashes, data-dir paths | Sprint 1 |
| `ingest` | git access, scan, Tree-sitter extractor + references, chunkers, graph builder | Sprints 1, 3 |
| `index` | SQLite store, BM25, full and incremental indexing, embedder, embedding cache, FAISS | Sprints 1-2, 6 |
| `retrieve` | tokenizer, BM25 / dense / hybrid, RRF, graph expansion, callers, rerank, HyDE, factory | Sprints 1-2, 4, 6 |
| `eval` | dataset format, metrics, runners, comparison tables, bootstrap, routing, localisation | Sprints 1-6 |
| `llm` | LLM interface, prompt cache, Gemini client | Sprint 3 |
| `verify`, `answer` | citation parser + checker; prompt, evidence, answer pipeline | Sprint 3 |
| `agent` | six tools (plus `line_history` outside evaluations), loop, router, routed system | Sprints 5-6 |
| `api` | `library` (logic), `subgraph` (graph to draw), `app` (FastAPI) | Sprint 7 |
| `web/` (repo root) | Next.js page: `app/`, `components/`, `lib/` (tested) | Sprint 7 |
| `tours` | call graph view, entry points, walkthroughs, groups, reading list, narration | Sprint 8 |

## Commands (Windows; venv lives outside OneDrive)
```
C:\Users\yaksh\codeatlas-env\venv\Scripts\activate
pip install -e ".[dev,dense,api]"        # "dense": sentence-transformers + PyTorch; "api": web server
pytest                                   # add CODEATLAS_FLASK_REPO=<flask clone> for the Flask checks
                                         # and CODEATLAS_RUN_MODEL_TESTS=1 to run the real model
ruff format src tests scripts && ruff check src tests scripts
mypy
codeatlas index <url-or-path> --rev <sha> [--chunker ast|fixed]
codeatlas index <url-or-path> --rev <new> --from <old>   # update instead of rebuild [--no-history]
codeatlas chunks <url-or-path> <file>    # inspect chunks of one file
codeatlas search <url-or-path> "query" [--retriever bm25|dense|hybrid|callers]
codeatlas eval --config configs/row2_dense_ast.yaml
codeatlas eval --config <a.yaml> <b.yaml> ... [--dataset datasets/flask_seed.jsonl]   # ablation table
codeatlas graph <url-or-path> Scaffold.route                    # callers, callees, bases
codeatlas ask <url-or-path> "question" [--trace out.json]       # needs GEMINI_API_KEY
codeatlas eval-answers --config configs/answers_hybrid.yaml configs/answers_no_retrieval.yaml
codeatlas ask <url-or-path> "question" --mode agent|routed [--max-tool-calls 8]
codeatlas eval-answers --config configs/s5_rag_hybrid.yaml configs/s5_agent.yaml [--dataset <jsonl>] [--limit N]
codeatlas eval-router --questions datasets/router_questions.jsonl --dataset datasets/flask_v2.jsonl  # no model calls
codeatlas eval-localization --config configs/swe_lite.yaml --instances <jsonl> --results-dir results/sprint6
python scripts/measure_reindex.py <flask clone> --rev <sha> --work <empty dir> --out <report.md>
codeatlas serve [--port 8000]                                  # web page + API, this machine only
python scripts/web.py install|test|build|dev                   # the page; npm runs outside the checkout
codeatlas eval-faithfulness --answers <run dir> --repo <url> --rev <sha> [--sample 40]
codeatlas eval-faithfulness --control <results dir>             # can the judge reject wrong code?
codeatlas review --sample <results dir> --out sheet.md          # tick boxes, then --check sheet.md
codeatlas eval-faithfulness --agreement <results dir>           # after a person fills the sample
codeatlas tour <url-or-path> --rev <sha> [--narrate] [--out tour.md]  # narrate uses the quota
codeatlas eval-tour --flows datasets/flask_flows.jsonl datasets/steam_flows.jsonl
codeatlas review --dataset <jsonl> --out sheet.md   # or --edges <labels>; then --check sheet.md
codeatlas review --dataset <jsonl> --spot-check 15 --out sheet.md   # random 15, report as "15 of M"
codeatlas search <url> "query" --path src/flask --kind method --tests exclude
codeatlas eval-graph --labels datasets/flask_edge_labels.jsonl
codeatlas search <url> "question" --config configs/row5_rerank.yaml --explain
python scripts/sweep_graph.py                                  # graph settings vs row 3 (dev)
```
Data (clones, indexes) goes to `$CODEATLAS_HOME` (default `~/.codeatlas`). Never put it inside the
OneDrive checkout.

## Rules
- Every new module ships with tests. Keep the agent loop, citation verifier and eval metrics small
  and read line by line — they decide the results.
- Downstream code never touches Tree-sitter objects; extractors emit `ingest.symbols.Symbol`.
- Source text comes from the git object DB at a pinned commit (`ingest.git`), never the working tree.
- Gold labels are `(file, line range)` spans matched by overlap, not chunk ids, so any chunker can
  be scored against the same dataset. Changing a dataset or metric definition needs a reviewed PR.
- Interfaces (`Retriever`, later `Embedder`, `LLM`, `Reranker`) exist so ablations swap
  implementations; don't add abstractions beyond that.
- Everyone must be able to explain every module in a viva. Prefer explicit code over cleverness.

## Gotchas found the hard way
- **tree-sitter is pinned to 0.25.2.** 0.26.0 returned corrupted `Node` objects (garbage
  positions, then an access violation) when nodes from `named_children` were read more than once.
  Re-test `tests/test_extractor_vs_ast.py` on the Flask checkout before bumping.
- Keep the `Tree` referenced while its nodes are in use (`extract_python` does).
- `tests/fixtures/` is excluded from ruff on purpose: its exact text and line numbers are asserted.
- Line numbers are 1-indexed inclusive; CRLF is normalized to LF at read time (counts unchanged).
- Plain RRF can bury an exact name (`Scaffold.route` returned `Scaffold.get`), hence
  `pin_exact_names`, which applies only when the whole query is a name.
- Timing and cache-dependent counts go in `metrics.json`; `config.json` must stay byte-reproducible.
- NumPy's type stubs need Python 3.12 (`requires-python` and mypy are set to 3.12).
- Never print, log or commit `GEMINI_API_KEY`; the client sends it in a header only.
- LLM replies are cached by (model settings, prompt): rerunning an eval is free and identical,
  but latency figures then come only from uncached calls.
- Changing the graph builder invalidates the edge labels: draw and label a new sample
  (`scripts/sample_edges.py`, new seed) instead of editing old labels to fit. (The `src.` prefix
  fix left the Flask graph identical, 6557 edges compared, so the labels still apply.)
- Module names drop a leading `src/`; the graph also matches `src.x` imports, for projects whose
  `src` folder is the package itself.
- Incremental updates reuse stored extractions: **bump `SCHEMA_VERSION` whenever the extractor
  or chunker output changes**, or updates will differ from fresh builds.
- The web server must stay on the loopback address with its Host and content-type checks:
  asking a question spends the model quota.
- Never run `npm install` inside the OneDrive checkout; use `scripts/web.py`.
- Bump `tours.model.TOUR_VERSION` when the tour generator or its record changes, or stored
  tours are served as they were. Do not tune the generator on the flow check sets.
- Search filters are a switch on `Toolbox` (like `line_history`): off in evaluation configs.
- A repository's id comes from its folder name for local clones; anything stored by id (edge
  labels) must not assume the folder is called `pallets__flask` (CI uses `flask-src`).
- Models copy the excerpt heading (`path lines 1-9`) into citations unless the prompt shows the
  exact form; the checker reads only `[path:1-9]`.
- Git timestamps have whole seconds and are often equal (rebases); order commits by ancestry.
- Changing `TOOL_HELP` or the agent prompt changes every cached agent prompt; add new tools
  behind a switch that evaluation configs leave off.
- Full `-flash` models returned frequent 503s; the default is the pinned
  `gemini-3.5-flash-lite`.
- Never tune on `flask_heldout.jsonl`. Write the protocol before running a comparison.
- Latency figures are only comparable when nothing else is using the CPU.
- Gemini free tier: 500 requests per day per model. A run stops after 3 consecutive model errors;
  rerunning resumes from the cache. Check `errors` in `metrics.json` before reading any table:
  failed questions are left out of the averages, which flatters the system that failed.
- In JSON mode Gemini sometimes returns `MALFORMED_FUNCTION_CALL` with no text; the client passes
  it on as an empty reply and the agent loop retries.
