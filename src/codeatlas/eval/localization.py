"""Issue localisation (SWE-bench style): given an issue's text, is the file that the real fix
changed among the first results?

Each instance has its own base commit. Instances of one repository are visited oldest first and
each index is updated from the previous one (see ``index.incremental``).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from codeatlas.core.models import Query, Repository
from codeatlas.eval.runner import RetrieverConfig, new_run_dir, versions
from codeatlas.eval.stats import paired_bootstrap
from codeatlas.index.incremental import update_index
from codeatlas.index.pipeline import build_index, index_exists, index_path, open_store
from codeatlas.ingest.chunker import get_chunker
from codeatlas.ingest.repo import resolve_repository
from codeatlas.retrieve.factory import EmbedderFactory, RetrieverContext, build_retriever

KS = (1, 5, 10)
CHUNKS_RANKED = 200  # chunks retrieved to obtain a ranking of files
METRICS = (*(f"file_recall@{k}" for k in KS), "mrr")


class Instance(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    instance_id: str
    repo: str  # "owner/name" on GitHub, or the path of a local clone
    base_commit: str
    created_at: str = ""
    problem_statement: str
    patch: str


class System(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    retriever: RetrieverConfig


class LocalizationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    chunker: str = "ast"
    repos: list[str] = Field(default_factory=list)  # empty: every repository in the file
    systems: list[System] = Field(min_length=1)

    @classmethod
    def load(cls, path: Path) -> LocalizationConfig:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_instances(path: Path) -> list[Instance]:
    lines = path.read_text(encoding="utf-8").splitlines()
    instances = [Instance.model_validate_json(line) for line in lines if line.strip()]
    if len({i.instance_id for i in instances}) != len(instances):
        raise ValueError(f"{path}: duplicate instance ids")
    return instances


def modified_files(patch: str) -> list[str]:
    """Files a unified git diff changes that existed before it (new files are left out)."""
    files = []
    for block in re.split(r"^diff --git ", patch, flags=re.MULTILINE)[1:]:
        header = block.split("\n@@", 1)[0]
        match = re.match(r'"?a/(.+?)"? "?b/', header)
        if match and "\nnew file mode" not in header:
            files.append(match.group(1))
    return files


def rank_files(paths: Iterable[str]) -> list[str]:
    """A file ranks where its best chunk ranks."""
    return list(dict.fromkeys(paths))


def score(files: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    wanted = set(gold)
    scores = {f"file_recall@{k}": len(wanted & set(files[:k])) / len(wanted) for k in KS}
    first = next((rank for rank, path in enumerate(files, start=1) if path in wanted), None)
    scores["mrr"] = 1 / first if first else 0.0
    return scores


def _source(repo: str) -> str:
    return repo if Path(repo).is_dir() else f"https://github.com/{repo}"


def _remove_index(path: Path) -> None:
    """Delete one index, and its commit folder if nothing else is in it."""
    shutil.rmtree(path, ignore_errors=True)
    if path.parent.is_dir() and not any(path.parent.iterdir()):
        path.parent.rmdir()


def run_localization(
    config: LocalizationConfig,
    instances: Sequence[Instance],
    *,
    home: Path | None = None,
    results_root: Path | None = None,
    embedder_factory: EmbedderFactory | None = None,
    progress: Callable[[str], None] = lambda message: None,
) -> Path:
    chosen = [i for i in instances if not config.repos or i.repo in config.repos]
    if not chosen:
        raise ValueError("no instance matches the configured repositories")
    chosen.sort(key=lambda i: (i.repo, i.created_at, i.instance_id))
    chunker = get_chunker(config.chunker)
    context = RetrieverContext(home=home)
    if embedder_factory is not None:
        context = RetrieverContext(home=home, embedder_factory=embedder_factory)

    out = new_run_dir((results_root or Path("results")) / config.name)
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    previous: Repository | None = None
    for number, instance in enumerate(chosen, start=1):
        started = time.perf_counter()
        repo = resolve_repository(_source(instance.repo), instance.base_commit, home)
        if not index_exists(repo, chunker, home):
            if previous is not None and previous.id == repo.id:
                update_index(repo, previous.indexed_commit, chunker, home)
            else:
                build_index(repo, chunker, home, history=False)
        if previous is not None and previous.indexed_commit != repo.indexed_commit:
            _remove_index(index_path(previous, chunker, home))
        previous = repo
        with open_store(repo, chunker, home) as store:
            chunks = {c.id: c for c in store.iter_chunks()}
            indexed = {f.path for f in store.iter_files()}
        gold = [path for path in modified_files(instance.patch) if path in indexed]
        if not gold:
            skipped.append({"instance_id": instance.instance_id, "reason": "no indexed gold file"})
            progress(f"[{number}/{len(chosen)}] {instance.instance_id} skipped: no gold file")
            continue
        row: dict[str, Any] = {
            "instance_id": instance.instance_id,
            "repo": instance.repo,
            "gold": gold,
            "chunks": len(chunks),
            "scores": {},
            "top_files": {},
        }
        query = Query(text=instance.problem_statement, repo_id=repo.id)
        for system in config.systems:
            retriever = build_retriever(
                system.retriever.type, dict(system.retriever.params), chunks.values(), context
            )
            results = retriever.retrieve(query, CHUNKS_RANKED)
            files = rank_files(chunks[r.chunk_id].file_path for r in results)
            row["scores"][system.name] = score(files, gold)
            row["top_files"][system.name] = files[: max(KS)]
        row["seconds"] = round(time.perf_counter() - started, 1)
        rows.append(row)
        summary = " ".join(f"{s.name}={row['scores'][s.name]['mrr']:.2f}" for s in config.systems)
        progress(
            f"[{number}/{len(chosen)}] {instance.instance_id} {len(chunks)} chunks "
            f"mrr {summary} ({row['seconds']}s)"
        )
        # saved as it goes, so an interrupted run leaves its results behind
        (out / "per_instance.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n"
        )

    digest = hashlib.sha256(
        "".join(i.model_dump_json() for i in sorted(chosen, key=lambda i: i.instance_id)).encode()
    ).hexdigest()
    snapshot = {"config": config.model_dump(), "instances_sha256": digest, "versions": versions()}
    (out / "config.json").write_text(json.dumps(snapshot, indent=2, sort_keys=True))
    metrics = {
        "instances": len(rows),
        "skipped": skipped,
        "overall": {
            s.name: {
                m: round(sum(r["scores"][s.name][m] for r in rows) / len(rows), 4) if rows else None
                for m in METRICS
            }
            for s in config.systems
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    (out / "report.md").write_text(report(config, rows, skipped), encoding="utf-8", newline="\n")
    return out


def report(
    config: LocalizationConfig, rows: Sequence[dict[str, Any]], skipped: Sequence[dict[str, str]]
) -> str:
    names = [s.name for s in config.systems]

    def table(subset: Sequence[dict[str, Any]]) -> list[str]:
        lines = ["| system | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
        for name in names:
            values = [sum(r["scores"][name][m] for r in subset) / len(subset) for m in METRICS]
            lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
        return lines

    lines = [
        f"# Issue localisation: {config.name}",
        "",
        f"{len(rows)} instances scored, {len(skipped)} skipped.",
        "",
    ]
    lines += [f"- skipped {s['instance_id']}: {s['reason']}" for s in skipped]
    if not rows:
        return "\n".join(lines) + "\n"
    lines += ["## All instances", *table(rows)]
    lines += ["", "## Paired differences (95% bootstrap; * = interval excludes zero)"]
    lines += ["| comparison | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            cells = []
            for metric in METRICS:
                diff = [r["scores"][second][metric] - r["scores"][first][metric] for r in rows]
                mean, low, high = paired_bootstrap(diff)
                mark = " *" if low > 0 or high < 0 else ""
                cells.append(f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]{mark}")
            lines.append(f"| {second} - {first} | " + " | ".join(cells) + " |")
    for repo in sorted({r["repo"] for r in rows}):
        subset = [r for r in rows if r["repo"] == repo]
        lines += ["", f"## {repo} (n={len(subset)})", *table(subset)]
    return "\n".join(lines) + "\n"
