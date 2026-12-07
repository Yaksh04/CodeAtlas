# CodeAtlas — Project Guide (after Sprint 1)

Oct 5, 2026 · @Aayman Ammar Shams

## The project in one minute

CodeAtlas will answer plain-English questions about a code repository ("Where is login handled?") with citations to exact files and line numbers. It is also a research project: we measure which search method finds the right code for which kind of question.

Sprint 1 of 8 is done. The system can now read a Python repository from GitHub, split it into function-sized pieces, search those pieces by keyword, and score its own search against 31 hand-labelled questions about the Flask web framework.

- **Works today:** parsing, chunking, keyword search, a command-line tool, and an evaluation harness that produces repeatable numbers.
- **Not built yet:** embeddings (meaning-based search), the code graph, AI-written answers, citation checking, and any user interface.
- **Code and tests:** about 1,900 lines of source and 1,000 lines of tests (84 automated tests), pushed to the `Yaksh` and `Kirtan` branches on GitHub.

## The problem and our approach

The usual "chat with your code" tool chops files into fixed-size text pieces, converts each piece into numbers (embeddings), finds the pieces most similar to the question, and hands them to an AI model. We build that too, but only as the **baseline to beat**.

Why the basic version falls short on real questions:

- **It cuts code in the wrong places.** Fixed-size pieces slice through the middle of functions and ignore structure.
- **Similarity search is fuzzy.** Asking for `validate_token` can return code that merely talks about tokens. In code, exact names matter.
- **Answers span several places.** A login request passes through a route, a handler and a service; no single piece holds the whole answer.

What CodeAtlas does differently:

1. **Structure-aware pieces.** A parser cuts the code into whole functions, methods and classes.
2. **Several search methods, combined.** Keyword search now; meaning-based search, a who-calls-whom graph, a re-ranker and an AI agent that explores the repo in later sprints.
3. **Verified citations.** Every `file:line` an answer cites will be checked against the real code (Sprint 3).
4. **Measure everything from day one.** An evaluation harness scores each method on labelled questions, so every claim has a number, including negative results.

**The research question:** for which kinds of software-engineering questions do embeddings, keyword search, structural graph search and agentic search each work best?

## How the system works, step by step

&#91;embedded content: indexing and search flow · 8 steps\]

Row A runs once per repository and commit. Row B runs for every question, and it is also how we score each experiment.

**Row A: indexing**

1. **Read files.** `repo.py` clones the repository and pins one commit. `git.py` and `scan.py` read every Python file from git's database at that commit.
2. **Parse code.** `python_extractor.py` uses Tree-sitter to find every function, method and class, with exact line numbers.
3. **Cut chunks.** `chunker.py` makes one chunk per symbol. This is the highlighted step and the main difference from basic RAG. The baseline chunker instead cuts every 40 lines.
4. **Save the index.** `pipeline.py` writes files and chunks into SQLite through `store.py`, plus a manifest that records the settings used.

**Row B: searching and scoring**

5. **Question.** `tokenize.py` splits the question into search words. `getUserById` also yields get, user, by and id.
6. **Rank chunks.** `bm25.py` scores every chunk with BM25 and adds a bonus when the question names a function that exists.
7. **Top results.** The best k chunks come back, each with a record of how it was scored.
8. **Score.** `metrics.py` checks whether each result overlaps the labelled correct lines and computes Recall@k and MRR. `runner.py` saves the outcome under `results/`.

## Key concepts in plain English

These are the terms the mentor is most likely to ask about. The last column ties each one back to this project.

| Term | Plain-English meaning | Why it matters here |
| --- | --- | --- |
| Repository, commit, pinned commit | A repository is a project's code. A commit is one saved snapshot, named by a 40-character SHA. "Pinned" means we always index one exact snapshot (Flask 3.1.3). | Line numbers only mean something for one exact version, so labels and results are tied to it. |
| Git object database | Git's internal store of every file version. We read files from it directly, not from the folder on disk. | We index exactly the committed code, and can later check citations against the same version. |
| Parsing and AST | Turning source code into a tree of its structure (module, classes, functions, statements), like a sentence diagram. AST = abstract syntax tree. | Lets us cut code at real boundaries, such as whole functions. |
| Tree-sitter | A fast parser library with grammars for many languages. | Our parser. Python first; other languages can be added later. |
| Symbol | A named thing in code: a function, method or class. | What the extractor finds in each file. |
| Chunk | The piece of code we index, search and score. In AST mode: one function, method, class header, or run of top-level statements. It records file, line range, name, text and a hash. | Everything we search and score is a chunk. |
| Fixed-window chunk | The naive baseline: every 40 lines, overlapping by 10, ignoring structure. | The approach we compare against. |
| Chunk id vs content hash | The id is a stable identity (file + qualified name + ordinal) that does not change when code is edited. The hash is a fingerprint of the text and changes with every edit. | Later, re-index only chunks whose hash changed (incremental indexing). |
| Qualified name | The full dotted path to a symbol, such as `flask.sansio.scaffold.Scaffold.route`. | Makes names unique and searchable. |
| Identifier-aware tokenizer | Splits text into search words. `getUserById` and `get_user_by_id` both become get, user, by, id, and the whole name is kept too. | Code names are compound words; people search by a part or by the whole name. |
| BM25 | A classic keyword-ranking formula. It rewards chunks that contain rare query words often, and penalises very long chunks. | Our first search method and the keyword baseline. |
| Exact-name bonus | Extra score for chunks whose name matches an identifier in the question, reduced when that name is defined in many places. | Makes a query for `validate_token` return that function first. |
| Embeddings (dense retrieval) | Converting text into lists of numbers so that similar meaning means nearby numbers, then searching by closeness. Sprint 2. | Finds related code even when the words differ. |
| Hybrid search and RRF | Run keyword and embedding search together and merge the two ranked lists with Reciprocal Rank Fusion (each result scores 1 / (rank + constant)). Sprint 2. | Combines the strengths of both methods. |
| Retriever | Anything that takes a question and returns ranked chunks. | One shared interface, so methods can be swapped in experiments. |
| Gold span | The hand-labelled correct location for a question: a file and a line range. | What search results are scored against. |
| Overlap matching | A result counts as correct if it is in the same file and its line range overlaps the gold range. | Lets different chunkers be scored on the same labels. |
| Recall@k | The share of correct locations that appear in the top k results (k = 1, 5, 10). | Measures whether the answer was found at all. |
| MRR | Mean Reciprocal Rank: the average of 1 / (rank of the first correct result). 1.0 means always first. | Measures how high the answer ranks. |
| Ablation | Adding one component at a time and measuring the change. | Our main experiment design (see the roadmap). |

## Tools and libraries, and why we chose them

| Tool | What it is | What we use it for | Why this one |
| --- | --- | --- | --- |
| Python 3.13 | The programming language | Everything in the backend | Required by the spec; the target repositories are Python too |
| Git | Version control | Cloning repositories, reading files at an exact commit | The object database gives a stable, exact view of the code |
| Tree-sitter, tree-sitter-python (pinned 0.25.2 and 0.25.0) | A parser library and its Python grammar | Finding every function, method and class with exact line numbers | Fast, tolerant of syntax errors, and has grammars for many languages |
| Pydantic v2 | A data-validation library | The shared data types (`Chunk`, `Query`, `Citation`, ...) | Rejects malformed data at the boundary; gives API schemas later |
| SQLite | A single-file database built into Python | Stores files and chunks for each index | No server to run; the durable source of truth |
| PyYAML | A YAML reader | Reading experiment configs in `configs/` | Human-readable, so an experiment is one small file |
| argparse | Python's built-in command-line parser | The `codeatlas` command | No extra dependency; easy to read |
| pytest, pytest-cov | A test framework and coverage plugin | The 84 automated tests | Standard, simple fixtures |
| ruff | A fast linter and formatter | Style and error checks | One tool for both jobs |
| mypy | A static type checker | Catches type mistakes before running | Keeps shared data contracts honest |
| GitHub Actions | Cloud automation on GitHub | Runs lint, types and tests on every push (written, not yet run) | Required by the spec |
| Flask (pallets/flask 3.1.3) | A popular Python web framework | Our first test repository, indexed and searched | Medium size, well known, 83 Python files |

**Planned for later sprints (not used yet):** FAISS (fast vector search), a code-embedding model via sentence-transformers, a cross-encoder re-ranker, NetworkX (the code graph), Gemini (the language model, behind a swappable interface), FastAPI (the web API), and Next.js with Monaco and React Flow (the web interface).

**Two choices to be ready to defend:**

- **BM25 is hand-written** (about 60 lines) instead of using the `rank_bm25` library. It is the baseline every other method is compared against, so its behaviour should be readable and testable.
- **tree-sitter is pinned to 0.25.2.** Version 0.26.0 returned corrupted nodes and crashed the process when we first indexed Flask. We found this by testing and documented it in `pyproject.toml`.

## File-by-file guide

The code lives in `src/codeatlas/`, split by job. Data flows roughly top to bottom: `ingest` reads and chunks code, `index` stores it, `retrieve` searches it, `eval` scores the search.

### Ingest: from a repository to chunks (`src/codeatlas/ingest/`)

| File | What it does |
| --- | --- |
| `git.py` | Talks to git. Lists the files at a commit and reads their contents straight from git's object database, using one long-running `git cat-file` process for speed. |
| `repo.py` | Turns a GitHub URL or local path into a `Repository` pinned to a full commit SHA. Clones if needed and only fetches when the requested commit is missing. |
| `scan.py` | Chooses which files to parse: Python only, under 1 MB, not binary, not in vendored folders. Marks test files and fixes Windows line endings. |
| `text.py` | Small helpers so line numbers mean the same thing everywhere (split on newline only; slice by 1-indexed inclusive lines). |
| `symbols.py` | The language-neutral result of parsing: `Symbol` (a function, method or class with its lines) and `ModuleBlock`. No Tree-sitter objects leave the extractor. |
| `python_extractor.py` | The Tree-sitter step. Walks the syntax tree and returns symbols with names, signatures, docstrings and exact line ranges. Handles decorators, async, nested classes, property setters and definitions inside `try/except`. |
| `chunker.py` | Turns symbols into `Chunk`s. `AstChunker` makes one chunk per symbol and splits oversized functions at statement boundaries. `FixedWindowChunker` is the baseline (40-line windows, 10-line overlap). |

### Index: storing and building (`src/codeatlas/index/`)

| File | What it does |
| --- | --- |
| `store.py` | The SQLite database: tables for the repository, files and chunks, with insert, lookup and iteration methods. |
| `pipeline.py` | The full indexing run: scan, chunk, save, and write a `manifest.json` recording the commit, chunker settings and statistics. One index per repository, commit and chunker. |
| `lexical.py` | The BM25 ranking algorithm itself, working on lists of words. Pure and easy to test. |

### Retrieve: searching (`src/codeatlas/retrieve/`)

| File | What it does |
| --- | --- |
| `tokenize.py` | The identifier-aware tokenizer: splits `getUserById`, `get_user_by_id` and `HTTPAuthMiddleware` into parts and keeps the whole name. |
| `bm25.py` | `BM25Retriever`: builds each chunk's searchable text (name repeated 3 times, file path, content), runs BM25, and adds the exact-name bonus. Each result records how it was scored. |
| `base.py` | The `Retriever` interface that every search method will implement. |
| `factory.py` | Builds a retriever from a config entry. Dense and hybrid retrievers will be registered here in Sprint 2. |

### Eval: measuring (`src/codeatlas/eval/`)

| File | What it does |
| --- | --- |
| `dataset.py` | Reads the question files (JSONL), checks them, and validates that every gold line range exists in the pinned commit. |
| `metrics.py` | Recall@k, file-level recall and MRR, by line-overlap matching. Small and pure, because these functions decide the results. |
| `runner.py` | Runs one configuration on one dataset and writes `config.json`, `metrics.json`, `per_question.jsonl` and `report.md` into `results/`. |

### Core and entry point

| File | What it does |
| --- | --- |
| `core/models.py` | The shared data types: `Chunk`, `Repository`, `SourceFile`, `Citation`, `Query`, `RetrievalResult`, and the question categories. Every other package depends on these. |
| `core/ids.py` | How chunk ids, content hashes and module names are made. Ids contain no line numbers or commit, so edits keep identity. |
| `core/paths.py` | Where clones and indexes are stored (`~/.codeatlas`, or `CODEATLAS_HOME`), deliberately outside the OneDrive folder. |
| `cli.py` | The `codeatlas` command: `index`, `chunks`, `search`, `eval`. |
| `llm/`, `verify/`, `agent/`, `api/`, `tours/` | Empty placeholders for later sprints. |

### Everything outside `src/`

| Path | What it is |
| --- | --- |
| `docs/SPEC.md` | The original design spec (the source of truth). |
| `docs/PLAN.md` | Our sprint plan and the decisions we recorded. |
| `CLAUDE.md` | Project context for AI coding sessions: layout, commands, rules, current status. |
| `README.md` | Short intro and quick-start commands. |
| `pyproject.toml` | Dependencies, pinned versions, and lint, type and test settings. |
| `.github/workflows/ci.yml` | The automated check run on every push (written, not yet run on GitHub). |
| `configs/bm25_ast.yaml`, `bm25_fixed.yaml` | The two experiments: BM25 over AST chunks, and over fixed windows. |
| `datasets/flask_seed.jsonl` | The 33 Flask questions with gold line ranges, pinned to one commit. |
| `scripts/build_flask_seed.py` | Builds that dataset. We choose the questions and target functions; Python's own `ast` module computes the line numbers. |
| `results/` | Output of each evaluation run (not stored in git). |
| `web/` | A placeholder for the Sprint 7 interface. |

### Tests (`tests/`, 72 test functions = 84 test cases once parameterised ones are counted)

| File | What it checks |
| --- | --- |
| `test_extractor.py` | Names, signatures, docstrings and exact line numbers on a purpose-built sample module full of tricky cases. |
| `test_extractor_vs_ast.py` | Our Tree-sitter results against Python's `ast` module on every Flask file. Two independent parsers must agree. |
| `test_chunker.py` | Chunk text equals the source lines; ids are unique and stable under edits; oversized functions split with no lost lines. |
| `test_tokenize.py` | Identifier splitting and the id and hash helpers. |
| `test_bm25.py` | BM25 against a hand-computed score, exact-name lookup, and the ambiguity discount. |
| `test_metrics.py` | Recall and MRR against values worked out by hand. |
| `test_index_pipeline.py` | Git reading, scanning, the store and a full index on a throwaway git repository. |
| `test_eval_runner.py` | Dataset validation and an end-to-end evaluation run, including that it is repeatable. |
| `test_flask_acceptance.py` | The Sprint 1 goals on real Flask: every chunk matches its source, the dataset is valid, exact names rank first. |
| `conftest.py`, `fixtures/` | A tiny sample repository that tests copy into a temporary git repo. |

## Results so far, and how to read them

Keyword search (BM25) puts the right code first much more often on AST chunks than on fixed windows (MRR 0.657 vs 0.458), but fixed windows catch the answer somewhere in the top 10 more often (0.892 vs 0.812). This is Flask 3.1.3, 31 answerable questions, k = 1, 5, 10.

| Question type | n | AST: MRR | AST: Recall@1 | AST: Recall@10 | Fixed: MRR | Fixed: Recall@1 | Fixed: Recall@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Symbol lookup ("find\_best\_app") | 8 | 0.917 | 0.875 | 1.000 | 0.358 | 0.125 | 1.000 |
| Definition ("Where is X defined?") | 6 | 0.917 | 0.833 | 1.000 | 0.639 | 0.500 | 0.833 |
| Single hop (one place has the answer) | 10 | 0.469 | 0.300 | 0.800 | 0.532 | 0.300 | 1.000 |
| Multi hop (answer spans several places) | 7 | 0.406 | 0.143 | 0.452 | 0.312 | 0.071 | 0.667 |
| **All** | **31** | **0.657** | **0.516** | **0.812** | **0.458** | **0.242** | **0.892** |

What the numbers say:

- **Keyword search is excellent at names.** On symbol lookup and definitions, AST chunks find the right function in the top 10 every time.
- **It is weak on "how does X work" questions.** Multi-hop Recall@10 is only 0.45. Those questions share few words with the code, which is the gap embeddings, the graph and the agent are meant to close.
- **AST chunks rank better; fixed windows catch more.** Our untested guess for the Recall@10 gap: a result counts as correct if it overlaps the gold lines at all, which favours big 40-line windows.

What the numbers do not say yet:

- Only 31 questions, so small differences are noise.
- We drafted the questions ourselves and a teammate has not reviewed them yet.
- No embedding or hybrid method has been run, so there is no claim yet that structure beats plain RAG.
- One symbol question (`stream_with_context`) scores as a miss at rank 1 only because it has three valid definitions and our label names one.

## Problems found, decisions made, and known limits

### Problems we hit and fixed

- **Parser crash.** tree-sitter 0.26.0 returned corrupted nodes and crashed Python when we first indexed Flask. Version 0.25.2 works, so we pinned it and wrote down why.
- **Auto-formatter damaged a test file.** The code formatter joined a deliberately multi-line function signature and shifted line numbers. Test fixtures are now excluded from it.
- **Spec file name.** The spec was `specs.md` but everything referred to `SPEC.md`. Renamed, because git and Linux treat the case difference as two different files.

### Design decisions, with the reason

- **Chunk by function, not by line count**, so each result is a meaningful unit of code.
- **Read code from git's object database at a pinned commit**, so we index exactly what was committed and line numbers stay valid.
- **Label answers as file and line ranges, not chunk ids**, so the AST and fixed-window chunkers are scored against identical labels.
- **A class chunk is only its header** (up to the first method). Methods are their own chunks, so nothing is duplicated.
- **Functions nested inside functions belong to their parent.** Definitions inside `if` or `try` blocks are still found.
- **Chunk ids exclude line numbers and commits.** An edit changes the hash but not the id, which later allows re-embedding only what changed.
- **Index data lives outside the OneDrive folder**, because syncing databases and clones causes locking problems.

### Known limits and open items

- The "any overlap counts" rule may favour large chunks. A stricter rule needs a reviewed change, because the spec forbids silently changing metrics.
- The label format cannot say "any of these spans is correct" (needed for functions with several definitions).
- Flask is likely in AI models' training data, so a no-retrieval control and a second, lesser-known repository are planned.
- The question set needs a teammate's review; the CI workflow has not run on GitHub yet.
- Two diagrams in the spec did not come through, so the architecture and roadmap figures are unseen.

## Roadmap: eight sprints and two gates

&#91;embedded content: roadmap · 8 sprints, 2 gates\]

The agent (Sprint 5) and the onboarding tours (Sprint 8) start only after the retrieval core and the evaluation have passed their gates. If time runs short, tours are cut before evaluation.

- **Next, Sprint 2:** embeddings with FAISS, hybrid search merged by RRF, the fixed-chunk-plus-embeddings baseline, a no-retrieval control run, and about 50 questions. Its main risk is choosing and installing an embedding model on Windows.
- **Sprint 3 finishes the MVP:** the code graph (defines, imports, inherits, calls) with a confidence on every edge, a citation verifier, and `codeatlas ask`.
- **Sprint 4 is the research core:** it measures whether graph expansion, a re-ranker and query rewriting actually help, and for which question types.
- **Sprints 5 to 8:** the agent and router, commit-aware indexing, the web interface, then tours and the final evaluation.

## Likely mentor questions, with suggested answers

| Question | Suggested answer |
| --- | --- |
| Why not just use embeddings and FAISS? | We will, as the baseline. But code has exact names and structure that similarity search blurs, and answers often span several files. The project measures when each method wins instead of assuming embeddings do. |
| What is new compared with normal code RAG? | Structure-aware chunks, several retrieval methods compared side by side, verified citations, and an evaluation that reports per question type which method works. The comparison is the contribution. |
| Why Tree-sitter, not regular expressions or Python's `ast`? | Tree-sitter is fast, keeps working on files with syntax errors, and has grammars for many languages, so other languages can be added later. We use `ast` only as an independent check. |
| How do you know the parser is correct? | Two independent parsers agree: our Tree-sitter results match Python's `ast` for the name and line range of every symbol in all Flask files. There are also 84 test cases and a rule that chunk text must equal the source lines. |
| How do you compare chunkers fairly when their boundaries differ? | Correct answers are labelled as file and line ranges, and a result counts if it overlaps that range. Any chunker is scored against the same labels. |
| Why does the fixed-window baseline score higher at Recall@10? | Probably because the "any overlap counts" rule favours big windows; we have not verified this yet. AST chunks still rank the right answer first far more often. We will test a stricter rule before drawing conclusions. |
| Isn't Flask already in the AI's training data? | Yes, which could flatter any method. We plan a no-retrieval control run and a second, lesser-known repository. |
| How will you stop the AI inventing citations? | Sprint 3 adds a verifier that checks each cited file exists at the indexed commit, the line range is valid, and the lines contain the named symbol. Unsupported claims are removed or marked unverified. |
| What happens when the code changes? | Chunk ids stay stable and content hashes change, so Sprint 6 can re-process only the chunks whose hash changed. A test will require that this gives the same index as a full rebuild. |
| What is the biggest risk? | Wrong edges in the who-calls-whom graph, because Python is dynamic. We store a confidence on each edge, measure edge precision on a hand-labelled sample, and treat the graph as a hint. Scope creep is the other risk, so we use gates. |
| How reliable are your numbers? | They are a baseline only: 31 questions, drafted by us, not yet reviewed by a teammate. No claim about embeddings or the graph is made until Sprints 2 to 4. |
| Did you write this code yourselves? | Be upfront: it was built with an AI coding assistant, driven by our spec and plan. The team's job is to review it and be able to explain every module, which is why the spec requires review and why this guide exists. |

## Live demo script

A five-minute demo that shows each stage. The paths are from Yaksh's machine; teammates will need their own Flask clone and virtual environment. Pass `--rev` every time, otherwise the tool indexes Flask's latest commit instead of the pinned one.

```
C:\Users\yaksh\codeatlas-env\venv\Scripts\Activate.ps1
$env:CODEATLAS_HOME = "C:\Users\yaksh\codeatlas-env\home"
cd C:\Users\yaksh\OneDrive\Desktop\CodeAtlas

# 1. Parse and index Flask at the pinned commit
codeatlas index https://github.com/pallets/flask --rev 22d924701a6ae2e4cd01e9a15bbaf3946094af65

# 2. See how one file was cut into chunks
codeatlas chunks https://github.com/pallets/flask src/flask/sansio/scaffold.py --rev 22d924701a6ae2e4cd01e9a15bbaf3946094af65

# 3. Search by an exact name
codeatlas search https://github.com/pallets/flask "Scaffold.route" -k 3 --rev 22d924701a6ae2e4cd01e9a15bbaf3946094af65

# 4. Score the search against the 33 labelled questions
codeatlas eval --config configs/bm25_ast.yaml
codeatlas eval --config configs/bm25_fixed.yaml

# 5. Run the automated tests
pytest
```

What to say at each step:

1. **Index.** It reads 83 files and produces 997 AST chunks (65 classes, 517 functions, 320 methods, 95 module blocks) in under two seconds.
2. **Chunks.** Each line shows a line range, a kind and a qualified name, so you can show that chunks follow function boundaries.
3. **Search.** `Scaffold.route` comes back first, then its class and a neighbouring method, with scores.
4. **Eval.** It prints the results table and lists the questions it missed. Open the newest folder under `results/` to show the saved settings, per-question detail and report.
5. **Tests.** Everything passes; four tests are skipped unless the Flask clone path is set in `CODEATLAS_FLASK_REPO`.

## Sprint 2: search by meaning, and the first comparison (added Nov 30, 2026)

The sections above describe the project as it stood after Sprint 1. Sprint 2 added **embedding search** and **hybrid search** and compared them with keyword search. Embeddings ranked results clearly better than keyword search. Combining the two did **not** rank better than embeddings alone.

### What is happening

1. Each chunk (file path, name and code) is turned into a list of numbers, called an embedding.
2. The question is turned into numbers the same way, and the chunks with the closest numbers come back.
3. **Hybrid** runs keyword and embedding search together and merges the two rankings with Reciprocal Rank Fusion (RRF).
4. One command runs several setups on the same questions and prints a comparison table.

### What is used

| Tool or model | Job |
| --- | --- |
| `BAAI/bge-small-en-v1.5` | Main embedding model: small, free (MIT licence), runs on a laptop CPU |
| `flax-sentence-embeddings/st-codesearch-distilroberta-base` | A code-trained model, for comparison |
| sentence-transformers and PyTorch (CPU) | Run the models locally: no API key, no code sent anywhere |
| FAISS | Finds the closest embeddings (exact search, no shortcuts) |
| NumPy and SQLite | Hold the numbers and cache them, so unchanged code is not embedded twice |

### What was done

| File | What it does |
| --- | --- |
| `index/embedder.py` | A swappable interface for embedding models |
| `index/embedding_cache.py`, `index/vector.py` | The cache and the FAISS search |
| `retrieve/dense.py` | Embedding search |
| `retrieve/fusion.py`, `retrieve/hybrid.py` | Merging rankings, and hybrid search |
| `eval/compare.py` | The side-by-side comparison table |
| `llm/base.py`, `llm/cache.py` | Groundwork for the AI model in Sprint 3 (nothing connected yet) |
| `configs/`, `datasets/flask_v2.jsonl` | One file per setup; 20 new questions (53 in total, 51 answerable) |

The first run embedded 997 chunks in about a minute; later runs reuse the cache. A search takes about 20 ms, against under 1 ms for keyword search.

### Results (Flask 3.1.3, 51 answerable questions)

Higher is better. MRR measures how high the first correct result ranks; Recall@k measures how much of the answer is in the top k.

| Setup | MRR | Recall@1 | Recall@10 |
| --- | --- | --- | --- |
| Row 1: fixed windows + embeddings (baseline) | 0.647 | 0.399 | 0.863 |
| Row 2: AST chunks + embeddings | **0.711** | **0.562** | 0.846 |
| Row 3: AST chunks + hybrid | 0.651 | 0.444 | 0.886 |
| Keyword only, fixed windows | 0.480 | 0.261 | 0.879 |
| Keyword only, AST chunks | 0.544 | 0.350 | 0.801 |
| Control: fixed windows + hybrid | 0.628 | 0.418 | **0.902** |
| AST chunks + code-trained model | 0.610 | 0.408 | 0.755 |

On the original 31 Sprint 1 questions, row 2 scores much higher (MRR 0.898), so the new questions are harder.

### What we can and cannot claim

The "interval" is a 95% range from resampling the questions. If it includes zero, the difference may be chance.

- **Supported:** embeddings rank better than keyword search (MRR +0.17, interval +0.07 to +0.27).
- **Supported:** hybrid ranks better than keyword search alone (+0.11, interval +0.04 to +0.17).
- **Not shown:** that hybrid and embeddings alone differ in ranking (-0.06, interval -0.14 to +0.01). Hybrid did put a correct result in its top 10 for all 7 questions where only one of the two methods had.
- **Not shown:** that AST chunks beat fixed windows overall (+0.06, interval -0.08 to +0.20). They do much better on name lookups (MRR 0.906 vs 0.469, only 8 questions).
- **Fixed windows return more text:** about 350 lines in the top 10 against 250. At an equal 200-line limit, embedding and hybrid results are about level across the two chunk types.
- **Weak spot:** "who calls X?" questions (embeddings on AST chunks: MRR 0.10, only 4 questions). The code graph in Sprints 3 and 4 targets this.
- **Code-trained model:** it scored lower, but it reads only 128 tokens and cut off 658 of 997 chunks. This is not a fair verdict on code models.

### Problems found and fixed

- Hybrid search for `Scaffold.route` returned `Scaffold.get` first. Now, when the whole query is just a name, the exact match goes first. Questions written in words are unaffected.
- Saved run settings included a timing value, so two identical runs differed. Timing now goes in the metrics file.
- The question file's fingerprint could differ between Windows and Linux because of line endings. Fixed.
- The project now needs Python 3.12 or newer (required for type checks with NumPy).

### Not done, and cautions

- The "no retrieval" control (asking an AI model with no search at all) moved to Sprint 3, because it needs an API key.
- The questions were drafted by the AI assistant and still need a teammate's review.
- Only one repository was tested, and Flask is probably in the models' training data.

### Try it

```
pip install -e ".[dev,dense]"
codeatlas search https://github.com/pallets/flask "how is the session cookie signed?" --retriever hybrid --rev 22d924701a6ae2e4cd01e9a15bbaf3946094af65
codeatlas eval --config configs/row1_dense_fixed.yaml configs/row2_dense_ast.yaml configs/row3_hybrid_ast.yaml
```

**Next, Sprint 3:** the code graph, AI-written answers (`codeatlas ask`) and citation checking, which completes the first full version.

## Sprint 3: the code graph and checked answers (added Nov 30, 2026)

Sprint 3 completes the first full version: you can **ask a question and get a written answer whose citations have been checked** against the code. It also builds a map of which code uses which, ready for Sprint 4.

### What is happening

**Building the code graph** (once per commit)

1. While parsing each file, we also record its imports, the calls it makes and each class's parent classes.
2. With all files in view, each name is matched to the function or class it refers to.
3. Each link is saved with how sure we are, because Python often cannot be resolved just by reading it.

| Confidence | Meaning | Example |
| --- | --- | --- |
| Resolved | One target, found by following names | `locate_app()`, `self.add_url_rule()` |
| Ambiguous | A plausible target, but the object's type is unknown | `app.route()`, or a subclass version of a method |
| Unresolved | Nothing in this repository; only the name is kept | calls into other libraries |

**Answering a question** (`codeatlas ask`)

1. Hybrid search picks the 8 most relevant chunks.
2. The chunks are shown to the AI model with line numbers, with the rule "cite `[file:start-end]` for every statement".
3. A checker tests each citation against the committed code.
4. Citations that fail are removed, and unsupported sentences are marked `[unverified]`.
5. If nothing passes, or the model says the code does not answer it, the system **declines to answer**.

**What the checker tests:** the file exists, the line numbers exist, those lines were actually shown to the model, and the function or class named in the sentence appears there.

### What is used

| Tool | Job |
| --- | --- |
| Gemini (`gemini-3.5-flash-lite`) | Writes the answers; called over its web API with the key in the `GEMINI_API_KEY` environment variable |
| Tree-sitter | Now also finds imports, calls and parent classes |
| SQLite | Also stores the graph (nodes and links) |
| Response cache | The same question is never paid for twice, so reruns are free and identical |

### What was done

| File | What it does |
| --- | --- |
| `ingest/python_references.py` | Collects imports, calls, parent classes and local variable names |
| `ingest/graph.py` | Matches names to targets and builds the graph |
| `verify/citations.py`, `verify/checker.py` | Read the citations in an answer and test them |
| `answer/prompt.py`, `answer/answerer.py` | The instructions to the model, and the question-to-answer pipeline |
| `llm/gemini.py` | The Gemini connection, with retries when the service is busy |
| `eval/answers.py`, `eval/edges.py` | Measure answer quality and graph accuracy |
| `datasets/flask_answers.jsonl` | 65 questions, 14 of which Flask cannot answer |
| `datasets/flask_edge_labels.jsonl` | 100 graph links checked one by one |

New commands: `codeatlas ask`, `codeatlas graph`, `codeatlas eval-answers`, `codeatlas eval-graph`. The test suite grew to 211 tests.

### Results: answers (65 questions)

The "no code shown" column is a control: the same model answering from memory.

| Measure | With code search | No code shown |
| --- | --- | --- |
| Citations that pass the check | **96.8%** | 54.7% |
| Answerable questions answered (of 51) | 96.1% | 49.0% |
| Unanswerable questions declined (of 14) | 100% | 100% |
| Answers citing the correct code | **90.2%** | 15.7% |

A typical answer took about 1 second.

### Results: graph accuracy (sample of 100 links)

| Link type | Correct |
| --- | --- |
| Resolved calls | 40 of 40 |
| Resolved parent-class links | 10 of 10 |
| Ambiguous calls, all files | 23 of 30 |
| Ambiguous calls, library code only | 10 of 20 |

Resolved links are reliable in this sample. Ambiguous links in library code are right only half the time.

### What we can and cannot claim

- **Supported:** showing the model the code makes a large difference, even for a well-known project like Flask.
- **A passing citation is not a correct answer.** It shows the cited lines exist and mention the right names, not that the sentence is true. An informal check of 18 answers found no false statements and two weak ones. A proper accuracy measure is not built yet.
- **The checker can be too strict.** The rejected citations that were traced pointed at relevant lines, and one correct answer was declined because the model wrote its citation in the wrong format.
- **Graph precision only.** The sample shows how often links are right, not how many real links are missing.

### Problems found and fixed

- A word like `cookie-session` was read as a function name `cookie`, which could pass a wrong citation. Fixed; the pass rate dropped slightly, from 97.4% to 96.8%.
- During testing, something on the network presented an untrusted security certificate. The connection was refused, and the tool now stops at once with advice instead of retrying.

### Cautions

- The questions and the link labels were prepared by the AI assistant. A teammate should spot-check them before quoting numbers.
- Your questions and the matching code snippets are sent to Google when you use `ask`.

### Try it

```
codeatlas ask https://github.com/pallets/flask "How is the session cookie signed?" --rev 22d924701a6ae2e4cd01e9a15bbaf3946094af65
codeatlas graph https://github.com/pallets/flask Scaffold.route --rev 22d924701a6ae2e4cd01e9a15bbaf3946094af65
codeatlas eval-answers --config configs/answers_hybrid.yaml configs/answers_no_retrieval.yaml
```

**Next, Sprint 4:** use the graph during search, re-rank the results with a second model, and rewrite queries, measuring whether each one actually helps.

## Sprint 4: testing three ways to improve search (added Nov 30, 2026)

Sprint 4 added three extras to search and measured whether each one helps. **None of them was reliably better than the hybrid search we already had**, so the default is unchanged. That is a real result: we now know what each extra costs and gives.

### What is happening

| Extra | What it does |
| --- | --- |
| Graph expansion | Takes the top results and also brings in code connected to them, such as the functions they call or are called by |
| Re-ranker | A second model reads the question and each of 30 candidates together, then re-orders them |
| HyDE (query rewriting) | The AI writes a made-up code snippet that might answer the question, and we also search for code that looks like it |

### How we kept the test honest

1. The settings and the decision rule were written down **before** anything was built (`docs/sprint4_protocol.md`).
2. We wrote 33 **new questions** and kept them aside.
3. Everything was compared on the 51 development questions first, then run **once** on the new ones.
4. A difference counts only if resampling the questions shows it is unlikely to be chance.

### What is used

| Tool or model | Job |
| --- | --- |
| The code graph from Sprint 3 | Finds connected code; now also records which tests exercise which code |
| `BAAI/bge-reranker-base` | The main re-ranker (about 1.1 GB, runs on the CPU) |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | A much smaller re-ranker, for comparison |
| Gemini | Writes the HyDE snippets |

### What was done

| File | What it does |
| --- | --- |
| `retrieve/expand.py` | Graph expansion: connected code may take 3 of the top 10 places |
| `retrieve/rerank.py` | Re-ranking |
| `retrieve/hyde.py` | Query rewriting |
| `eval/stats.py` | Tests whether a difference is bigger than chance |
| `scripts/sweep_graph.py` | Tries ten graph settings, one change at a time |
| `datasets/flask_heldout.jsonl` | The 33 questions kept aside |
| `configs/row4...`, `row5...`, `row6...`, `abl_...` | One file per experiment |

`codeatlas search` can now use any experiment file (`--config`) and show how each result was found (`--explain`).

### Results

MRR: how high the first correct result ranks. R@10: how much of the answer is in the top 10. Higher is better.

| Setup | Development MRR | Development R@10 | New questions MRR | New questions R@10 | Seconds per question |
| --- | --- | --- | --- | --- | --- |
| Hybrid (starting point) | 0.651 | 0.886 | 0.670 | 0.891 | under 0.2 |
| + graph | 0.648 | 0.846 | 0.670 | 0.909 | under 0.2 |
| + graph + re-ranker | 0.655 | 0.908 | 0.776 | 0.907 | 11 to 15 |
| + graph + re-ranker + HyDE | 0.674 | 0.908 | 0.776 | 0.922 | 8 to 20 |
| Hybrid + HyDE only | 0.742 | 0.886 | 0.658 | 0.876 | about 1.3 |
| Hybrid + re-ranker only | 0.660 | 0.918 | 0.776 | 0.922 | 8 to 12 |
| Row with the small re-ranker | 0.723 | 0.879 | 0.714 | 0.907 | 1.4 to 2.2 |

### What we can and cannot claim

- **Graph expansion did not help** on either set of questions, with any of the settings tried.
- **Why:** the missing code is usually connected to the top results, but among many other connected pieces, and we do not yet choose the right one well.
- **HyDE** improved ranking on the development questions (MRR +0.09) but not on the new ones.
- **The re-ranker** improved ranking on the new questions (MRR +0.11) but not on the development ones, and it is roughly 100 times slower.
- **Combining both question sets** (84 questions, an extra look done after seeing the results), nothing was clearly better than hybrid. HyDE came closest on MRR (+0.05), with the low end of its range at zero.
- **The spec's goal "hybrid plus graph beats embeddings alone" is not met.**

### One decision for the team

By the rule written beforehand, the re-ranker's win on the new questions would make it the default. It was **not** switched on, because the win did not appear on the development questions and each question would take 8 to 15 seconds. The team should decide.

### Cautions

- 33 and 51 questions are small samples, written by the AI assistant, still needing a teammate's review.
- The new questions have now been used once; testing further choices needs fresh ones.
- Only Flask was tested.

### Try it

```
codeatlas search https://github.com/pallets/flask "who calls save_session?" --config configs/row4_graph.yaml --explain --rev 22d924701a6ae2e4cd01e9a15bbaf3946094af65
codeatlas eval --config configs/row3_hybrid_ast.yaml configs/abl_hybrid_hyde.yaml
```

**Next, Sprint 5:** an AI agent that explores the code step by step, and a router that chooses the right method for each question.

## Sprint 5: an agent that explores, and a router (added Nov 30, 2026)

Sprint 5 added two new ways to answer a question and compared them with what we had. Both work. **The agent was not clearly better than one search**, so one search stays the default.

### What is happening

| Way of answering | What it does |
| --- | --- |
| One search (what we had) | Searches once, then the AI writes the answer from what was found |
| Agent | The AI chooses what to look at next, step by step, up to 8 steps, then answers |
| Router | Reads the question and picks a method: simple questions get one search, "who calls this?" uses the code graph, multi-step and history questions go to the agent |

The agent has six tools: search code, find where something is defined, find where it is used, read lines, list a folder, and read the change history. It may only cite lines that a tool actually showed it, and the same citation checker applies.

### What is used

| Tool | Job |
| --- | --- |
| A loop we wrote ourselves | Asks the AI for the next step, runs it, shows the result, repeats. No agent framework, so every decision can be explained |
| Pattern rules | The router: a short ordered list, and it reports which rule it used |
| Gemini (`gemini-3.5-flash-lite`) | Chooses steps and writes answers |

### What was done

| File | What it does |
| --- | --- |
| `agent/tools.py` | The six tools |
| `agent/loop.py` | The step-by-step loop and its limits |
| `agent/router.py`, `agent/routed.py` | Picks the method and runs it |
| `eval/routing.py`, `datasets/router_questions.jsonl` | Tests the router on 50 labelled questions |
| `configs/s5_...` | One file per system compared |
| `docs/sprint5_protocol.md` | The rules written before testing, and the results |

A new score was added, **gold coverage**: how many of the places that matter for a question the answer actually cites. It shows the difference between half an answer and a whole one.

### Results

Development questions were used while building; the new questions were kept aside. The middle three columns are gold coverage (higher is better).

| System | Development (51) | New questions (33) | Multi-step, both sets (18) | AI calls per question | Seconds per question |
| --- | --- | --- | --- | --- | --- |
| One search | 0.807 | 0.828 | 0.611 | 1.0 | about 1.1 |
| One search + re-ranker | 0.843 | 0.869 | 0.620 | 1.0 | about 9.7 |
| Router | 0.853 | 0.859 | 0.657 | about 1.2 | varies |
| Agent | 0.902 | 0.833 | 0.769 | about 3.2 | about 3.9 |

### What we can and cannot claim

- **We cannot say the agent is better.** It scored higher on multi-step questions, but with only 18 of them the difference could be chance. On the new questions alone the gap was small. **The spec's goal for the agent is not met.**
- **The router did slightly better than one search** across both sets (+0.04), but not clearly on the new questions alone. Most of the gain comes from "who calls this?" questions answered from the code graph.
- **An idea to test next:** on "who calls this?" questions the agent and router did better; on debugging questions the agent did worse. We noticed this after seeing the results and the groups are tiny, so it is not yet a finding.
- **The agent looks around very little:** about 2 of its 8 steps.
- **The router often misses multi-step questions** and treats them as simple ones (it sent 4 of 18 to the agent).

### Problems found and fixed

- The AI sometimes replied in a form our program treated as a crash, which stopped 8 questions in the first run. It is now treated as a bad reply and the agent asks again. It still cost one question later.
- The first full run also stopped at the AI service's free limit of 500 requests a day; it was finished after the limit reset.
- The AI used a slightly different name for one tool setting; both names are now accepted.

### Cautions

- History questions ("why was this changed?") usually end in "not enough evidence", because only lines of code can be cited. To be fixed in Sprint 6.
- The router and its test questions were written by the same author, so its scores are optimistic.
- All questions were written by the AI assistant and still need a teammate's review.
- The new questions have now been used twice; testing further choices needs fresh ones.
- Only Flask has been tested.

### Try it

```
codeatlas ask https://github.com/pallets/flask "How does a request reach the view function?" --mode agent --rev 22d924701a6ae2e4cd01e9a15bbaf3946094af65
codeatlas eval-router --questions datasets/router_questions.jsonl --dataset datasets/flask_v2.jsonl
```

**Next, Sprint 6:** updating the index when the code changes, instead of rebuilding it.

## A second project, and better "who calls this?" search (added Nov 30, 2026)

Until now everything was tested on Flask. We added a second, little-known project: your Steam game success predictor.

### What was done

- **Fixed a bug it exposed:** the tool assumed the `src` folder is only a container. In this project it is the package itself, so none of its internal imports were connected (0 of 210; now 60).
- **Wrote 60 questions** about it from the code, before running any search. They were written by the AI assistant and not yet reviewed.
- **Compared seven search methods.** None was clearly better or worse than our default. One result from Flask (meaning-based search beating keyword search) did **not** repeat.
- **Added a new method:** for "who calls this?" questions, the callers recorded in the code graph are listed first.

| "Who calls this?" questions | Before | After |
| --- | --- | --- |
| Your project (9) | 0.30 | 0.93 |
| Flask, development (4) | 0.19 | 1.00 |
| Flask, new questions (5) | 0.31 | 0.84 |

The score is how high the first correct result ranks (1.00 means first place). No question got worse, and other kinds of question are unaffected. It is now the default when you ask a question.

**Limits:** the questions name the function exactly; vaguer wording gets ordinary search. Whether the final answers improve has not been measured.

## Sprint 6: keeping up with changing code (added Nov 30, 2026)

### What is happening

| Feature | What it does |
| --- | --- |
| Incremental indexing | After new commits, only the changed files are read again |
| Change history | Each piece of code records who last changed it and in which commit |
| History tool | The agent can look this up to answer "when and why did this change?" |
| Bug-report test | Given a real bug report, can search find the file that was fixed? |

### What was done

| File | What it does |
| --- | --- |
| `ingest/history.py` | Reads the change history from git (names and messages, never e-mail addresses) |
| `index/incremental.py` | Updates an index from an earlier one |
| `eval/localization.py` | The bug-report test |
| `scripts/measure_reindex.py` | Times updates and checks they match a full rebuild |
| `.github/workflows/index-on-push.yml` | Updates the index automatically on GitHub (not yet tried there) |

### Results

**Speed, on 20 real Flask commits:** rebuilding from nothing takes about 68 seconds; updating takes about 0.8 seconds. The updated index was identical to a rebuilt one every time.

**Bug reports (41 real ones from a public benchmark, five of its smaller projects plus Flask):**

| Search method | Right file in top 10 | Right file first |
| --- | --- | --- |
| Keyword | 78% | 32% |
| Meaning-based | 88% | 39% |
| Both combined | 90% | 39% |

Combined search clearly beat keyword search. It did not clearly beat meaning-based search. These six are among the benchmark's smaller projects, so the numbers cannot be compared with published ones.

### Problems found and fixed

- When two commits had the same time, the tool picked "who changed this last" arbitrarily. It now follows the order of the history.
- A correct history answer was rejected because of how the commit number was formatted.

### Cautions

- The history tool has been tried on one question only. The citation check covers the code lines shown, not what the answer says about the commit.
- The GitHub automation has never run, because nothing is uploaded yet.

### Try it

```
codeatlas ask https://github.com/pallets/flask "When did session signing start accepting fallback keys?" --mode routed --rev 22d924701a6ae2e4cd01e9a15bbaf3946094af65
codeatlas ask https://github.com/Yaksh04/steam-game-success-predictor "What calls predict_game?" --rev 3220f6b776c40694a9bde8a5d1db3c34f77392b5
```

The second command sends parts of that project's code to Google.

**Next, Sprint 7:** a web interface.

## Sprint 7: a web page you can demonstrate (added Nov 30, 2026)

### What is happening

CodeAtlas now has a web page. You pick a project, type a question and choose how to answer it.

| On the page | What it shows |
| --- | --- |
| Answer | Each citation is a button; sentences that could not be checked are marked |
| Code | The file with the cited lines highlighted |
| How it was found | The agent's steps as they happen, or each search result and why it was picked |
| Code graph | The functions involved and which calls which; click one to explore |

### What is used

| Tool | Job |
| --- | --- |
| FastAPI | The server between the page and CodeAtlas; sends progress live |
| Next.js | The web page |
| Monaco | The code viewer (the same one VS Code uses) |
| React Flow | The code graph |

### What was done

| File | What it does |
| --- | --- |
| `api/library.py`, `api/subgraph.py` | What the page needs: files, search, graph, answers |
| `api/app.py` | The web server and its safety checks |
| `web/` | The page itself |
| `eval/faithfulness.py` | A second AI checks whether the cited lines really show what each sentence says (first run on Dec 1, see the end) |

The server only works on your own computer, and the page loads nothing from other websites.

### Answers on your Steam project (60 questions)

| Way of answering | Gold coverage | AI calls per question |
| --- | --- | --- |
| One search | 0.707 | 1.0 |
| One search with "who calls this?" improvement | **0.773** | 1.0 |
| Agent | 0.790 | 3.6 |
| Router | not finished (daily limit reached) | |

- **The "who calls this?" improvement clearly made answers better**, at no extra cost. This is the first change shown to improve the answers.
- The agent scored a little higher, but not clearly, and costs more than three times as much.

### Cautions

- The citation check shows the lines are real, not that the sentence is true. The new truth check has not been run yet, and needs a person to label a sample before its numbers can be trusted.
- The GitHub automations have never run.
- All test questions are written by the AI and still need a teammate's review.

### Try it

```
python scripts/web.py install
python scripts/web.py build
codeatlas serve
```

Then open http://127.0.0.1:8000.

**Next, Sprint 8:** guided tours of a project, and the final evaluation.

## Sprint 8: guided tours and the final checks (added Nov 30, 2026)

### What is happening

A newcomer can now ask CodeAtlas for a tour of a project. It works without any AI calls.

| Part of the tour | What it shows |
| --- | --- |
| Map | Files that depend on each other, grouped, with arrows showing who uses whom |
| Walkthroughs | Step-by-step paths from where the program starts, each step with its code |
| Reading list | Ten files for the first week: the most relied on and recently changed |

### What was done

| File | What it does |
| --- | --- |
| `tours/` | Finds starting points, follows calls, groups files, writes the tour |
| `tours/narrate.py` | Optionally lets the AI reword the tour, keeping only sentences whose citation passes (run on Dec 2, see below) |
| `eval/tour.py` | Checks whether the tour shows a project's main flows |
| `retrieve/filters.py` | Search can be limited to a folder, a kind of code, or exclude tests |
| `eval/review.py` | Makes tick-box sheets so the team can check the AI-written questions |

### Results

| | Flask | Your Steam project |
| --- | --- | --- |
| Main flows the tour showed | 4 of 10 | 4 of 5 |
| Steps with a checked citation | 40 of 40 | 66 of 66 |

- **The tour shows large flows well** (handling a web request, predicting a game's success) and misses many small ones.
- **Two reasons:** only 8 walkthroughs are shown, and calls the program decides while running cannot be followed.
- The list of main flows was written by the AI, so a teammate should write their own.

### Problems found and fixed

- The first GitHub test run would have failed, because a test expected the Flask folder to have a particular name.
- One kind of empty AI reply crashed a question; the agent now retries it.
- A wrong address or version now gives a short error message.

### Cautions

- Not yet done: the user test and the team's review of questions.
- The GitHub automations have not run on GitHub; their steps pass on Windows and Linux here.

### Try it

```
codeatlas tour https://github.com/pallets/flask --rev 22d924701a6ae2e4cd01e9a15bbaf3946094af65
codeatlas serve
```

## The last AI runs (added Dec 2, 2026)

### What is happening

Everything that needed the AI service has now been run. What remains needs people.

### Answers on your Steam project, now complete

| Way of answering | Gold coverage | AI calls per question |
| --- | --- | --- |
| One search | 0.707 | 1.0 |
| One search with "who calls this?" improvement (default) | 0.773 | 1.0 |
| Agent | 0.790 | 3.7 |
| Router | **0.822** | 1.4 |

The router did best here, but its lead over the default rests on 5 questions and did not show on Flask, so the default is unchanged.

### Are the sentences true?

A second AI read each sentence next to the code it cites.

| | One search | Agent |
| --- | --- | --- |
| Sentences fully shown by their code | 91% to 94% | 82% to 87% |

- **The agent says more, but more of it goes beyond the code shown.** On Flask this difference is clear.
- **The checking AI can be wrong:** given unrelated code on purpose, it rejected 57 of 60 and accepted 2.
- It is the same AI that wrote the answers. A person must label 40 sentences before these figures can be trusted.

### AI-worded tours

The first try lost 47 sentences because the AI wrote its references in a form the checker cannot read. The request was reworded, and all 106 tour steps now have checked AI wording. About 1 sentence in 10 still says a little more than its code shows.

### What is left for the team

| Task | How |
| --- | --- |
| Label 40 sentences | Tick boxes in `results/review/faithfulness.md` |
| Check the questions and code links | The other sheets in `results/review/` |
| Write 5 to 10 main flows by hand | A teammate who has not seen a tour |
| Test the tours with classmates | `docs/user_test.md` |
| Upload the code and watch the GitHub checks | Commit and push |
