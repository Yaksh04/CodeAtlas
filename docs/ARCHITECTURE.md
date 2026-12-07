# Architecture

Diagrams of what is built (the spec's embedded diagrams did not survive its export).

## Indexing path
Run by `codeatlas index`, and by the GitHub workflow on a push.

```mermaid
flowchart LR
  git[("git objects at one commit")] --> scan["scan files"]
  scan --> parse["Tree-sitter: symbols and references"]
  parse --> chunk["AST chunks"]
  parse --> graphb["graph builder<br/>defines, imports, calls, inherits, tests"]
  git --> history["blame and commit log"]
  chunk --> db[("SQLite index<br/>per repository and commit")]
  graphb --> db
  history --> db
  old[("earlier commit's index")] -. "--from: reparse changed files only" .-> parse
  db -. "built when first searched" .-> search["BM25 (memory)<br/>FAISS + embedding cache"]
```

## Question path
Run by `codeatlas ask` and the web page.

```mermaid
flowchart TD
  q(["question"]) --> mode{"mode"}
  mode -->|"one search (default)"| retr["callers(hybrid)<br/>BM25 + dense, fused;<br/>call sites first for 'who calls X'"]
  mode -->|routed| router["rule-based router"]
  mode -->|agent| agent["agent loop, at most 8 tool calls<br/>search, definition, references,<br/>read lines, list, git log, line history"]
  router -->|"lookup, explain"| retr
  router -->|"history, flow"| agent
  router -->|references| refs["graph call sites"]
  retr --> llm["model writes a cited answer"]
  refs --> llm
  agent --> verify
  llm --> verify["citation checker:<br/>file, lines, shown to the model, named symbol"]
  verify -->|"something passes"| answer(["answer; failed citations removed,<br/>unsupported sentences marked"])
  verify -->|"nothing passes"| abstain(["abstain"])
```

Retrievers measured but not used by default: graph expansion, cross-encoder re-ranker, HyDE.

## Tour path
Run by `codeatlas tour`; the web page builds the same tour without a model.

```mermaid
flowchart LR
  db[("index")] --> groups["group files (Louvain)"]
  db --> entry["find entry points"]
  entry --> flows["walkthroughs along resolved calls"]
  db --> reading["reading list: PageRank + recent commits"]
  groups --> check["citation checker"]
  flows --> check
  reading --> check
  check --> tour(["tour (JSON, Markdown, web page)"])
  tour -. "--narrate: model wording, kept only if its citation passes" .-> tour
```

## Evaluation
| command | measures |
|---|---|
| `eval` | retrieval: MRR, recall@k, paired bootstrap |
| `eval-answers` | citation validity, abstention, gold coverage, calls, tokens, latency |
| `eval-faithfulness` | whether cited lines show what each sentence says (model judge, wrong-code control, human sample) |
| `eval-graph` | edge precision against hand labels |
| `eval-router` | routing accuracy |
| `eval-localization` | SWE-bench Lite file localisation |
| `eval-tour` | main flows recovered by a tour |
| `review` | sheets for people to check questions and labels |

## Roadmap as built
| phase | sprints | gate | state |
|---|---|---|---|
| 1. Parse, search, measure | 1-2 | eval harness runs | passed |
| 2. Graph and verified answers | 3-4 | A: citation validity reported; B: every retrieval claim has a number | passed; F1's "beats dense" not met |
| 3. Agent, commits | 5-6 | agent beats single-shot on multi-step | **not met** |
| 4. Interface, tours | 7-8 | demonstrable end to end | built; user test not run |
