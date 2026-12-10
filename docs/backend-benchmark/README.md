# Backend query benchmark

Run on 10 December 2026 against Flask 3.1.3, pinned to commit
`22d924701a6ae2e4cd01e9a15bbaf3946094af65` with 997 AST chunks from 83 source files. The
[benchmark dataset](../../datasets/backend_queries.yaml) contains the 12 queries,
gold source spans, and required answer facts.

## Multi-hop follow-up

The follow-up reruns the same three multi-hop questions against the original Flask commit
and applies the same rubric. On a flow query, the API's RAG mode reserves up to two of its
eight evidence slots for resolved callees of the top search result. It still generates the
answer from one fixed set of excerpts. RAG, Agent, and Routed now ask for the outcome of each
relevant step. Agent's definition lookup follows resolved base classes for inherited methods.
A definition on the named class takes precedence.

The fixture update covers the current structured evidence replies and still exercises
citation rejection, bounded repair, cache reuse, and streaming. The full backend suite
passed all **470 tests**, including the Flask acceptance and real embedding tests.
Ruff and mypy also passed.

| Mode | Strict answers, before → after | Citation coverage, before → after | Facts covered after |
| --- | ---: | ---: | ---: |
| RAG | 0/3 → 2/3 | 83.3% → 100.0% | 7/8 |
| Agent | 0/3 → 1/3 | 83.3% → 100.0% | 4/8 |
| Routed | 0/3 → 0/3 | 83.3% → 83.3% | 3/8 |

RAG passed the configuration and callback queries. Agent passed the callback query.
Both Agent and Routed used `go_to_definition("Flask._find_error_handler")` to retrieve
the inherited implementation at `src/flask/sansio/app.py:823–846`. The three answers
to that query each omitted part of the required handler-selection behavior. BM25 covered
66.7% of gold spans on the three queries, as in the initial run.

The mean model calls per multi-hop query were 1.33 for RAG, 5.33 for Agent, and 4.00 for
Routed, including answer repair.

| Query | BM25 | RAG | Agent | Routed |
| --- | --- | --- | --- | --- |
| M01 · Configuration from an environment variable | [BM25](multi-hop-recheck/screenshots/m01-bm25.png) | [RAG](multi-hop-recheck/screenshots/m01-rag.png) | [Agent](multi-hop-recheck/screenshots/m01-agent.png) | [Routed](multi-hop-recheck/screenshots/m01-routed.png) |
| M02 · Callback registration and response processing | [BM25](multi-hop-recheck/screenshots/m02-bm25.png) | [RAG](multi-hop-recheck/screenshots/m02-rag.png) | [Agent](multi-hop-recheck/screenshots/m02-agent.png) | [Routed](multi-hop-recheck/screenshots/m02-routed.png) |
| M03 · Blueprint and application error handlers | [BM25](multi-hop-recheck/screenshots/m03-bm25.png) | [RAG](multi-hop-recheck/screenshots/m03-rag.png) | [Agent](multi-hop-recheck/screenshots/m03-agent.png) | [Routed](multi-hop-recheck/screenshots/m03-routed.png) |

[Follow-up trace](multi-hop-recheck/outputs.jsonl) · [Follow-up grades](multi-hop-recheck/grades.json)

## Initial results

| Mode | Source coverage | Citation coverage | Strict answer accuracy | Facts covered | Mean model / tool calls | Median wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 83.3% | — | — | — | 0 / 0 | 2.8 ms |
| Conventional RAG | 87.5% | 87.5% | 5/12 (41.7%) | 14/25 | 1.08 / 0.00 | 1.36 s |
| Agentic tool calling | 95.8% | 95.8% | 8/12 (66.7%) | 19/25 | 4.58 / 2.50 | 4.08 s |
| Routed | 87.5% | 87.5% | 6/12 (50.0%) | 16/25 | 2.75 / 1.33 | 1.38 s |

| Query type | BM25 full source coverage | RAG strict | Agent strict | Routed strict |
| --- | ---: | ---: | ---: | ---: |
| Direct function calling | 3/3 | 3/3 | 3/3 | 3/3 |
| Single hop | 2/3 | 1/3 | 3/3 | 2/3 |
| Multi-hop | 1/3 | 0/3 | 0/3 | 0/3 |
| Explanation | 3/3 | 1/3 | 2/3 | 1/3 |

Agent passed three more questions than conventional RAG and used about 4.2 times as many
model calls. The strict accuracy gain came from two single-hop questions and one explanation.
On the three multi-hop queries, Agent averaged seven model calls per question and RAG averaged
one. These wall times include provider latency. The longest Agent request took 105.4 seconds.

BM25 recorded **Hit@1 of 8/12**, **Hit@8 of 11/12**, and **MRR@8 of 0.771**. Its output
is ranked locations, so the accuracy comparison uses gold-span coverage for BM25.

All 36 API requests returned a terminal answer event. RAG and Routed each recorded one
abstention. Citation checks passed for 21 of 22 RAG citations, 32 of 32 Agent citations,
and 28 of 28 Routed citations. [Raw trace](outputs.jsonl) · [Answer grades](grades.json)

## Method

| Mode | Backend path |
| --- | --- |
| BM25 | `Library.search(retriever="bm25", k=8)` on the production AST index. Uses lexical ranking with identifier boosts and returns ranked source locations. |
| Conventional RAG | `POST /api/ask` with `mode="rag"`. The production retriever selects up to eight chunks using BM25 and BGE with caller-aware retrieval. Gemini synthesizes an answer from that fixed evidence set. |
| Agentic tool calling | `POST /api/ask` with `mode="agent"`. Gemini requests read-only repository tools through CodeAtlas's JSON protocol, sees the results, and writes an answer. The search tool shares RAG's retriever. |
| Routed | `POST /api/ask` with `mode="routed"`. CodeAtlas routes the query to a fixed retrieval pass, static call sites, or the agent, based on its wording. |

The three answer modes used live Gemini 3.5 Flash-Lite and CodeAtlas's production citation
checks. The runner calls the FastAPI application through its in-process HTTP test client
and saves the complete server-sent event stream. BM25 uses the library entry point because
the public search endpoint uses the caller-aware retriever. The same query text goes to each
mode. The runner warms both retrievers before recording wall times and gives each answer mode
its own prompt-cache directory. Call counts include answer-repair calls.

- **Source coverage** is the fraction of a query's gold spans that overlap a returned BM25
  hit in the top eight or an excerpt made available to an answer mode. This compares evidence
  availability across all four modes. Agents can gather excerpts over multiple tool calls.
- **Citation coverage** uses the same overlap test for passing citations in the final answer.
  Verified and location-only citations both count. A passing citation establishes source
  location and, where applicable, symbol presence. The answer review checks factual correctness.
- **Strict answer accuracy** requires every rubric fact, passing citations covering every
  required gold span, and no material contradiction. Errors and abstentions count as misses.
- **Facts covered** counts rubric facts expressed correctly in the answer, including
  equivalent wording. The strict score also checks coverage and contradictions.
- **Exact tool compliance** requires a successful `go_to_definition` call with the requested
  symbol. It is scored separately from the three direct queries' answer accuracy.
- **BM25 rank** is the first result overlapping any gold span. Hit@1, Hit@8 and MRR@8 summarize
  rank; coverage measures how much of the required evidence the eight results contain.

Each percentage is a macro-average across equally weighted questions unless the table gives
a count. The answer review is a single rubric pass. All questions are answerable and cover one
repository at one revision, with some adapted from existing Flask evaluations. The sample
measures known-answer query performance.

## What differed by query type

- **Direct function calls.** BM25 put the correct definition first on all three queries.
  All three answer modes reported the correct locations. Agent executed the requested
  `go_to_definition` call with the right symbol three times. Routed classified all three
  as `explain` and used RAG. [D01 Agent trace](screenshots/d01-agent.png) ·
  [D01 Routed response](screenshots/d01-routed.png)
- **Single hop.** Agent reformulated the template question as a search for `autoescape`,
  found the exact implementation, and answered with the full extension list. The first-pass
  retrievers missed that span. RAG and Routed abstained. [S03 BM25](screenshots/s03-bm25.png) ·
  [S03 RAG](screenshots/s03-rag.png) · [S03 Agent](screenshots/s03-agent.png)
- **Multi-hop.** Agent, RAG, and Routed each scored 83.3% citation coverage and 0/3 strict
  answers. All three found both steps of the configuration and callback flows. Each omitted
  that `from_pyfile` loads values via `from_object` and that each callback's return value
  becomes the current response. On the error-handler query, all three missed the source
  that defines blueprint and application precedence. BM25's first hit was relevant on all
  three queries, with complete span coverage on one. [M01 Agent](screenshots/m01-agent.png) ·
  [M02 RAG](screenshots/m02-rag.png) · [M03 Routed](screenshots/m03-routed.png)
- **Explanations.** RAG's JSON-formatting answer linked to the exact implementation and
  reversed the debug condition for `compact=None`. The code uses two-space indentation
  in debug mode when `compact=None`. This case has full citation coverage and a failed
  factual grade. [E02 RAG](screenshots/e02-rag.png)

## Query screenshots

Each link opens a browser screenshot of the recorded backend response, including the
ranked results, answer and citation checks, or tool output as applicable. The
[raw trace](outputs.jsonl) includes every SSE event, its structured payload, and the
computed source and citation coverage. The [answer grades](grades.json) record the rubric
counts and why responses missed the strict score.

| Query | BM25 | RAG | Agent | Routed |
| --- | --- | --- | --- | --- |
| D01 · Definition of `get_debug_flag` | [BM25](screenshots/d01-bm25.png) | [RAG](screenshots/d01-rag.png) | [Agent](screenshots/d01-agent.png) | [Routed](screenshots/d01-routed.png) |
| D02 · Definition of `has_app_context` | [BM25](screenshots/d02-bm25.png) | [RAG](screenshots/d02-rag.png) | [Agent](screenshots/d02-agent.png) | [Routed](screenshots/d02-routed.png) |
| D03 · Definition of `get_root_path` | [BM25](screenshots/d03-bm25.png) | [RAG](screenshots/d03-rag.png) | [Agent](screenshots/d03-agent.png) | [Routed](screenshots/d03-routed.png) |
| S01 · Session cookie expiry | [BM25](screenshots/s01-bm25.png) | [RAG](screenshots/s01-rag.png) | [Agent](screenshots/s01-agent.png) | [Routed](screenshots/s01-routed.png) |
| S02 · Default endpoint name | [BM25](screenshots/s02-bm25.png) | [RAG](screenshots/s02-rag.png) | [Agent](screenshots/s02-agent.png) | [Routed](screenshots/s02-routed.png) |
| S03 · Template autoescaping | [BM25](screenshots/s03-bm25.png) | [RAG](screenshots/s03-rag.png) | [Agent](screenshots/s03-agent.png) | [Routed](screenshots/s03-routed.png) |
| M01 · Configuration from an environment variable | [BM25](screenshots/m01-bm25.png) | [RAG](screenshots/m01-rag.png) | [Agent](screenshots/m01-agent.png) | [Routed](screenshots/m01-routed.png) |
| M02 · From `after_this_request` registration to invocation | [BM25](screenshots/m02-bm25.png) | [RAG](screenshots/m02-rag.png) | [Agent](screenshots/m02-agent.png) | [Routed](screenshots/m02-routed.png) |
| M03 · Blueprint and application error handlers | [BM25](screenshots/m03-bm25.png) | [RAG](screenshots/m03-rag.png) | [Agent](screenshots/m03-agent.png) | [Routed](screenshots/m03-routed.png) |
| E01 · Request context during streaming | [BM25](screenshots/e01-bm25.png) | [RAG](screenshots/e01-rag.png) | [Agent](screenshots/e01-agent.png) | [Routed](screenshots/e01-routed.png) |
| E02 · Readable and compact JSON | [BM25](screenshots/e02-bm25.png) | [RAG](screenshots/e02-rag.png) | [Agent](screenshots/e02-agent.png) | [Routed](screenshots/e02-routed.png) |
| E03 · Purpose and behavior of `NullSession` | [BM25](screenshots/e03-bm25.png) | [RAG](screenshots/e03-rag.png) | [Agent](screenshots/e03-agent.png) | [Routed](screenshots/e03-routed.png) |

## Backend test suite

The initial `pytest -q -p no:cacheprovider` run reported **438 passed, 26 failed, 3
skipped**. The failures included 11 agent tests, eight answer tests, six API tests, and one
incremental-index test. The incremental test required Flask parent commits beyond the
one-commit checkout used for the query benchmark. It passed on rerun after fetching more
history. The two embedding smoke tests and the hybrid exact-name Flask acceptance test
passed when enabled separately, covering all three initial skips. The 25 answer, agent,
and API failures prompted the fixture update in the follow-up.

The answer and API failures include scripted model replies that use inline citations, which
the current validator rejects because it expects `claims` with `evidence_ids`. For example,
`test_single_pass_streams_retrieval_then_answer` received an abstention after the scripted
reply failed validation. The mocked Groq API tests send the same style of replies. Agent
failures also include assertions for old parse behavior, abstention reasons, and model-call
counts. The live benchmark used Gemini. [Answer contract](../../src/codeatlas/answer/evidence.py)
· [API fixtures](../../tests/test_api.py)

## Reproduce

From the repository root in PowerShell, with the Gemini credential set and the development,
API and dense extras installed:

```powershell
python scripts/benchmark_backend.py --home .codeatlas/backend-recheck --out results/backend-recheck.jsonl
python scripts/benchmark_backend.py --type multi_hop --home .codeatlas/backend-recheck --out results/multi-hop-recheck.jsonl
npm.cmd install --prefix .codeatlas/benchmark/browser playwright-core@1.65.2
$env:NODE_PATH = Join-Path $PWD '.codeatlas/benchmark/browser/node_modules'
$chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe'
node scripts/capture_backend_benchmark.cjs results/backend-recheck.jsonl results/backend-screenshots $chrome
```

Use a fresh `--home` for uncached measurements. Pass `--checkout` if the pinned Flask commit
is already in a local clone.
