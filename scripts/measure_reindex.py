"""Sprint 6, part 1: is an updated index identical to a fresh one, and how much faster is it?

Takes the most recent first-parent commits up to ``--rev`` that change a ``.py`` file. Each is
updated from its parent and compared with a from-scratch build; then all of them are applied one
after another and the end result is compared again. See docs/sprint6_protocol.md.

Usage:
    python scripts/measure_reindex.py <repo> --rev <sha> --work <empty dir> --out <report.md>
"""

from __future__ import annotations

import argparse
import shutil
import statistics
import time
from pathlib import Path

from codeatlas.core.models import Repository
from codeatlas.index.embedder import DEFAULT_EMBEDDER, SentenceTransformerEmbedder
from codeatlas.index.incremental import index_differences, update_index
from codeatlas.index.pipeline import DB_NAME, build_index, index_path, open_store
from codeatlas.ingest.chunker import get_chunker
from codeatlas.ingest.git import run_git
from codeatlas.ingest.repo import resolve_repository
from codeatlas.retrieve.dense import embedding_text

CHUNKER = get_chunker("ast")


def texts_of(repo: Repository, home: Path) -> list[str]:
    with open_store(repo, CHUNKER, home) as store:
        return [embedding_text(c) for c in store.iter_chunks()]


def database(repo: Repository, home: Path) -> Path:
    return index_path(repo, CHUNKER, home) / DB_NAME


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("--rev", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    scratch_home, update_home, chain_home = (args.work / n for n in ("scratch", "update", "chain"))
    head = resolve_repository(args.repo, args.rev, scratch_home)
    source = head.local_path

    def at(commit: str) -> Repository:
        return resolve_repository(source, commit, scratch_home)

    commits = (
        run_git(
            Path(source),
            "log",
            "--first-parent",
            f"--max-count={args.count}",
            "--format=%H",
            head.indexed_commit,
            "--",
            "*.py",
        )
        .decode()
        .split()[::-1]  # oldest first
    )

    embedder = SentenceTransformerEmbedder(DEFAULT_EMBEDDER)
    embedder.embed_documents(["warm up"])  # load the model outside the timings

    def embed_seconds(texts: list[str]) -> float:
        if not texts:
            return 0.0
        started = time.perf_counter()
        embedder.embed_documents(texts)
        return time.perf_counter() - started

    rows = []
    mismatches: list[str] = []
    for commit in commits:
        parent = run_git(Path(source), "rev-parse", f"{commit}^1").decode().strip()
        build_index(at(parent), CHUNKER, update_home)
        old_texts = set(texts_of(at(parent), update_home))
        full = build_index(at(commit), CHUNKER, scratch_home)
        stats = update_index(at(commit), parent, CHUNKER, update_home)
        different = index_differences(
            database(at(commit), update_home), database(at(commit), scratch_home)
        )
        mismatches += [f"{commit[:12]}: {table}" for table in different]
        new_texts = [t for t in texts_of(at(commit), update_home) if t not in old_texts]
        rows.append(
            {
                "commit": commit,
                "py_files": len(stats.parsed),
                "full": full,
                "update": stats.index,
                "blamed": stats.blamed,
                "new_texts": len(new_texts),
                "embed": embed_seconds(new_texts),
            }
        )
        print(
            f"{commit[:12]} parsed {len(stats.parsed)} full {full.seconds:.2f}s "
            f"update {stats.index.seconds:.2f}s new texts {len(new_texts)} "
            f"{'IDENTICAL' if not different else 'DIFFERENT ' + str(different)}",
            flush=True,
        )
        for home in (scratch_home, update_home):
            shutil.rmtree(index_path(at(parent), CHUNKER, home), ignore_errors=True)

    # one chain: every update starts from the previous result
    first_parent = run_git(Path(source), "rev-parse", f"{commits[0]}^1").decode().strip()
    build_index(at(first_parent), CHUNKER, chain_home)
    previous = first_parent
    for commit in commits:
        update_index(at(commit), previous, CHUNKER, chain_home)
        previous = commit
    last = commits[-1]
    chain = index_differences(database(at(last), chain_home), database(at(last), scratch_home))
    mismatches += [f"chain to {last[:12]}: {table}" for table in chain]

    all_texts = texts_of(at(last), scratch_home)
    full_embed = embed_seconds(all_texts)

    def median(values: list[float]) -> float:
        return statistics.median(values)

    lines = [
        "# Incremental indexing",
        "",
        f"Repository `{head.id}`, {len(rows)} commits up to `{head.indexed_commit[:12]}`.",
        f"Consistency: {len(rows)} single updates and one chain of {len(rows)}; "
        f"**{'all tables identical' if not mismatches else f'{len(mismatches)} MISMATCHES'}**.",
        *[f"- {m}" for m in mismatches],
        "",
        "| median seconds | from scratch | update |",
        "|---|---|---|",
    ]
    for phase in ("parse", "history", "write"):
        lines.append(
            f"| {phase} | {median([r['full'].phases[phase] for r in rows]):.2f} | "
            f"{median([r['update'].phases[phase] for r in rows]):.2f} |"
        )
    full_index = median([r["full"].seconds for r in rows])
    updated = median([r["update"].seconds for r in rows])
    embed = median([r["embed"] for r in rows])
    lines += [
        f"| index total | {full_index:.2f} | {updated:.2f} |",
        f"| embedding new texts | {full_embed:.2f} ({len(all_texts)} texts, measured once) | "
        f"{embed:.2f} (median {median([r['new_texts'] for r in rows]):.0f} texts) |",
        f"| index + embedding | {full_index + full_embed:.2f} | {updated + embed:.2f} |",
        "",
        "## One-file commits",
    ]
    one = [r for r in rows if r["py_files"] == 1]
    if one:
        totals = [r["update"].seconds + r["embed"] for r in one]
        lines.append(
            f"{len(one)} of {len(rows)} commits changed one `.py` file. Update plus embedding: "
            f"median {median(totals):.2f}s, worst {max(totals):.2f}s."
        )
    lines += [
        "",
        "## Per commit",
        "| commit | .py parsed | blamed | new texts | scratch s | update s | embed s |",
        "|---|---|---|---|---|---|---|",
        *[
            f"| `{r['commit'][:12]}` | {r['py_files']} | {r['blamed']} | {r['new_texts']} | "
            f"{r['full'].seconds:.2f} | {r['update'].seconds:.2f} | {r['embed']:.2f} |"
            for r in rows
        ],
        "",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines[:22]))


if __name__ == "__main__":
    main()
