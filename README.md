# CodeAtlas

Structure-aware, agentic codebase intelligence: AST-level retrieval, a code graph, verified
`file:line` citations, and an evaluation harness that measures which retrieval strategy works
for which kind of question.

Design: [docs/SPEC.md](docs/SPEC.md) · Plan and decisions: [docs/PLAN.md](docs/PLAN.md) ·
Contributor/agent notes: [CLAUDE.md](CLAUDE.md)

## Status: all planned features built; some checks still pending

Results and what they do not show: [docs/REPORT.md](docs/REPORT.md). Diagrams:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

The [backend query benchmark](docs/backend-benchmark/README.md) compares BM25, RAG,
agentic tool calling, and Routed across four query types, with screenshots and per-query scores.

```
pip install -e ".[dev,dense,api]"   # "dense" pulls in PyTorch for the embedding models

# index a repo at a pinned commit (clones into ~/.codeatlas, or $CODEATLAS_HOME)
codeatlas index https://github.com/pallets/flask --rev 22d924701a6ae2e4cd01e9a15bbaf3946094af65

# add --rev <the same sha> to the commands below if that commit is not the repo's HEAD
# after new commits, update an index instead of rebuilding it
# codeatlas index <repo> --rev <new commit> --from <indexed commit>

codeatlas chunks https://github.com/pallets/flask src/flask/sansio/scaffold.py
codeatlas search https://github.com/pallets/flask "Scaffold.route"
codeatlas search https://github.com/pallets/flask "where are cookies signed?" --retriever hybrid
codeatlas graph https://github.com/pallets/flask Scaffold.route   # callers and callees

# needs the selected provider's API key (see LLM setup below)
codeatlas ask https://github.com/pallets/flask "How is the session cookie signed?"
codeatlas eval-answers --config configs/answers_hybrid.yaml configs/answers_no_retrieval.yaml

# let the model explore with tools, or let the router pick the strategy; prints each step
codeatlas ask https://github.com/pallets/flask "How does a request reach the view function?" --mode agent
codeatlas ask https://github.com/pallets/flask "What calls save_session?" --mode routed

# see how each result was found, using any experiment config
codeatlas search https://github.com/pallets/flask "who calls save_session?" --config configs/row4_graph.yaml --explain

# score one config, or several at once (prints an ablation table) -> results/
codeatlas eval --config configs/row2_dense_ast.yaml
codeatlas eval --config configs/row1_dense_fixed.yaml configs/row2_dense_ast.yaml configs/row3_hybrid_ast.yaml
```

## LLM setup

Groq uses the official Python SDK, installed by `pip install -e .` (rerun this after updating
an existing checkout). Gemini keeps its standard-library HTTPS client. Set environment
variables in the shell that runs CodeAtlas (including the API server). For Groq in PowerShell:

```powershell
$env:LLM_PROVIDER = "groq"
$env:GROQ_API_KEY = "<your Groq API key>"
$env:GROQ_MODEL = "openai/gpt-oss-120b"  # optional; this is the default
```

For Gemini (the default when `LLM_PROVIDER` is unset):

```powershell
$env:LLM_PROVIDER = "gemini"
$env:GEMINI_API_KEY = "<your Gemini API key>"
```

In bash/zsh, use `export LLM_PROVIDER=groq`, `export GROQ_API_KEY="..."` and optionally
`export GROQ_MODEL="..."` (or the Gemini equivalents). Variables are read from the process
environment; `.env` files are not loaded automatically. Only the selected provider's key is
required. Keep keys out of source control.

The selection applies to `ask` in `rag`, `agent` and `routed` modes, `serve`, `tour --narrate`
and the default faithfulness judge. An explicit `--model groq:<model>` or
`--model gemini:<model>` (or `--judge`) overrides `LLM_PROVIDER`; `--model groq` uses
`GROQ_MODEL`. Existing evaluation and HyDE YAML files pin Gemini for reproducibility: to run
them with Groq, change their `llm` setting to `groq` or `groq:<model>` in a copied config.

Groq uses its [chat completions API](https://console.groq.com/docs/api-reference) and
[JSON object mode](https://console.groq.com/docs/structured-outputs). Agent tool calls keep
CodeAtlas's existing `{"tool": "name", "args": {...}}` / `{"answer": "..."}` protocol.
Prompts, citation checks and token/latency reporting use the existing shared paths. Responses
are cached separately by provider, model, generation settings, JSON mode and prompt.

RAG, Agent and routed answers share a locally validated `claims` / `evidence_ids` contract.
The backend assigns `E1`, `E2`, etc. to excerpts actually shown, resolves selected IDs to the
existing source spans, and applies the citation verifier before rendering source links.
Missing or invalid references allow one answer-only repair using the same evidence, without
repeating retrieval or the agent loop. Failed repairs withhold unsupported claims and explain
the failure; verified claims can still be displayed. Versioned prompts isolate older cached
answers, and invalid answer/repair entries are evicted. Validated repairs can replace a bad
cached answer. This contract does not require provider-native JSON schemas.

## Tour a repository
```
# groups of files, walkthroughs from the entry points, and a reading list; no API key needed
codeatlas tour https://github.com/pallets/flask --rev <sha> --out tour.md
# let the model reword it (kept only where its citations pass)
codeatlas tour https://github.com/pallets/flask --rev <sha> --narrate
```

## Web interface
Needs Node.js 24 or newer, and the selected provider's API key to answer questions (see LLM setup).

```
python scripts/web.py install   # packages are kept outside the checkout
python scripts/web.py build
codeatlas serve                 # open http://127.0.0.1:8000
```
It lists the repositories you have indexed. Each answer shows its checked citations (click one to
see the highlighted lines), the steps that led to it and a graph of the code involved.
**Tour the code** shows the architecture map, the walkthroughs and the reading list.

## Layout
```
src/codeatlas/   core · ingest · index · retrieve · verify · answer · llm · agent · eval
                 api · tours
tests/           pytest; fixtures/ holds a tiny sample repo
configs/         one YAML per retriever configuration (ablation row)
datasets/        eval questions with (file, line-range) gold spans, pinned to a commit
scripts/         dataset builders
docs/            SPEC.md, PLAN.md, REPORT.md, ARCHITECTURE.md, experiment protocols
web/             Next.js page (see web/README.md)
```
