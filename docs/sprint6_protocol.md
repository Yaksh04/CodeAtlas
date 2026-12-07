# Sprint 6 experiment protocol: commit-aware indexing and issue localisation

Written on 2026-11-30 **before** the incremental updater, the history storage or the localisation
runner were written or run.

## Part 1: incremental indexing (spec F3)

### Claims to test
1. **Consistency:** updating an index from commit A to commit B gives the same files, chunks,
   graph and commit records as building B from scratch.
2. **Speed:** a one-file commit updates "in seconds rather than minutes".

### Method
Flask: the 20 most recent first-parent commits up to tag 3.1.3 that change a `.py` file, each
updated from its parent. Also one chain: all 20 updates applied one after another, compared with
a from-scratch build of the last commit.

Per commit: from-scratch and update times (parsing, history, graph), and the number of chunks
whose embedding text is new. Embedding time is measured on the new texts for the update, and on
all chunks once for the from-scratch figure (CPU, model already loaded, empty cache).

Consistency passes only if every compared table is identical. A single mismatch is a failure to
fix and report, not to average away.

## Part 2: issue localisation on SWE-bench Lite (file level)

### Data
`princeton-nlp/SWE-bench_Lite`, test split. Subset chosen by size before any run, because dense
indexing on a CPU is slow for the largest projects: `pallets/flask`, `psf/requests`,
`mwaskom/seaborn`, `pytest-dev/pytest`, `pylint-dev/pylint`, `pydata/xarray`. All instances of
these repositories are used (41 instances); none are dropped for their results. The other six
repositories (259 of the 300 instances, including django and sympy) are **not** covered, so
figures are not comparable with published leaderboard numbers. Dataset revision
`6ec7bb89b934`; instance file hash `d6ac1a243fed9090`.

### Task and measures
Query = the issue text, unchanged. Index = the repository at the instance's base commit. Gold =
the files the reference patch modifies (files it creates are excluded; an instance with no
remaining gold file is excluded and counted).

A file's rank is the rank of its best chunk. Report file recall@1/5/10 and MRR of the first gold
file; paired bootstrap (95%) between systems.

### Systems
`bm25`, `dense` (bge-small), `hybrid`, all on AST chunks with test files excluded (the patches
being located change source files). Settings otherwise copied from the Flask configs, except
that hybrid fuses 200 candidates per source instead of 50, so that a ranking of files can be
formed from 200 chunks. No tuning.
No language model is used.

### Limits known in advance
- The embedding model reads only the first 512 tokens of a long issue.
- Issues often name the file or function, which favours lexical search.
- The model behind the embeddings may have seen these popular repositories.

## Deviations
1. Per-phase times are reported as parse, history and write; the graph is not timed apart from
   writing the database.
2. After the first re-indexing measurement the tests found a bug: when commits had equal
   timestamps, the "last changed by" commit was chosen by its id. Fixed (the commit graph now
   decides) and the measurement repeated; the figures below are from the repeat. The first run
   also found every table identical, with 5.05 s from scratch and 0.59 s per update.

## Results: incremental indexing (2026-11-30)
Flask, 20 commits up to 3.1.3, one CPU laptop.

**Consistency: every table identical in all 20 single updates and in the chain of 20.**

| median seconds | from scratch | update |
|---|---|---|
| parse | 0.51 | 0.20 |
| history (blame and log) | 4.18 | 0.11 |
| write (graph and database) | 0.20 | 0.20 |
| index total | 5.05 | 0.62 |
| embedding | 63.27 (997 texts, measured once) | 0.14 (median 1 new text) |
| **index + embedding** | **68.32** | **0.76** |

The 11 commits that changed one `.py` file took 0.63 s median, 0.80 s worst, to update and embed.
**F3's two conditions are met locally.** On a project of Flask's size, indexing without
embeddings is already a matter of seconds, so nearly all the saving is embedding. The workflow
that runs this on GitHub has not been run.

## Results: issue localisation (41 SWE-bench Lite instances, none skipped)
Each instance here has exactly one gold file, so file recall@k is the share of issues whose file
is in the first k files.

| system | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| bm25 | 0.317 | 0.707 | 0.780 | 0.487 |
| dense | 0.390 | 0.756 | 0.878 | 0.547 |
| hybrid | 0.390 | 0.829 | 0.902 | 0.572 |

| paired difference (95%) | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| dense - bm25 | +0.073 [-0.073, +0.220] | +0.049 [-0.122, +0.220] | +0.098 [-0.024, +0.220] | +0.060 [-0.048, +0.167] |
| hybrid - bm25 | +0.073 [-0.049, +0.195] | +0.122 [-0.024, +0.268] | **+0.122 [+0.024, +0.220]** | **+0.085 [+0.004, +0.163]** |
| hybrid - dense | +0.000 [-0.098, +0.098] | +0.073 [-0.024, +0.171] | +0.024 [-0.049, +0.122] | +0.025 [-0.037, +0.086] |

| MRR by repository | n | bm25 | dense | hybrid |
|---|---|---|---|---|
| pytest | 17 | 0.537 | 0.577 | 0.594 |
| pylint | 6 | 0.477 | 0.611 | 0.600 |
| requests | 6 | 0.533 | 0.387 | 0.502 |
| xarray | 5 | 0.240 | 0.587 | 0.564 |
| seaborn | 4 | 0.500 | 0.364 | 0.521 |
| flask | 3 | 0.528 | 0.750 | 0.611 |

Reading:
- Hybrid is shown to beat BM25 on recall@10 and MRR, the latter only barely. Two of twelve
  comparisons exclude zero; hybrid over dense is not shown.
- Which of BM25 and dense does better varies by repository; the per-repository samples are too
  small to say why.
- These are 41 instances from six of the smaller projects, so the figures cannot be set beside
  published SWE-bench results.

## Change history for the agent (not measured)
`line_history(file, start, end)` shows which commit last changed each line; the lines are
citable. It is on in `ask --mode agent|routed` and off in evaluation configs, so earlier prompts
are unchanged. Commit ids that the tool showed are stripped of code formatting before the
citation check, which would otherwise read them as code names. The check covers the cited lines
only: **what an answer says about a commit is not verified.**

One manual question on Flask (not in any dataset) named the right commit, date, author and
message, confirmed with `git log`; before the formatting fix the same reply had been withheld.
No history question set exists yet.
