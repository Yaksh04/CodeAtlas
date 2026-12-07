"""Evaluate answers: citation validity, abstention, and whether answers cite the right place.

Definitions (all over the citations and sentences *as the model wrote them*, before filtering):

* ``citation_validity``      share of citations that pass every check (``verified`` or
                             ``location_only``)
* ``symbol_verified_rate``   share that also contain a symbol the sentence names (``verified``)
* ``claim_support_rate``     share of sentences needing support that have a passing citation
* ``answered_answerable``    share of answerable questions that got an answer
* ``abstained_unanswerable`` share of unanswerable questions that were refused
* ``abstention_accuracy``    share of all questions where answering or refusing was right
* ``cited_gold``             share of answerable questions whose answer has a passing citation
                             overlapping a gold span (refusals count as misses)
* ``evidence_has_gold``      share of answerable questions where the gold span was shown to the
                             model: the ceiling retrieval puts on ``cited_gold``
* ``gold_coverage``          mean over answerable questions of the share of a question's gold
                             spans that a passing citation overlaps (0 for a refusal); separates
                             half an answer from a whole one on multi-step questions

None of these says an answer is *correct*; that needs the faithfulness check (a judge and a
hand-checked sample), which is not built yet.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from codeatlas.agent.build import build_agent, build_routed
from codeatlas.answer.build import build_answerer
from codeatlas.answer.prompt import PROMPT_VERSION
from codeatlas.core.models import Answer, CitationStatus
from codeatlas.eval.dataset import EvalQuestion, load_dataset, validate_against_repo
from codeatlas.eval.metrics import hits, mean
from codeatlas.eval.runner import RetrieverConfig, new_run_dir, versions
from codeatlas.eval.stats import paired_bootstrap
from codeatlas.ingest.repo import resolve_repository
from codeatlas.llm.base import LLM, LLMError
from codeatlas.llm.factory import build_llm
from codeatlas.retrieve.factory import EmbedderFactory, RetrieverContext

MAX_CONSECUTIVE_ERRORS = 3  # e.g. a used-up daily quota: stop rather than fail every question


class AnswerEvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    repo: str
    rev: str
    chunker: Literal["ast", "fixed"] = "ast"
    mode: Literal["rag", "no_retrieval", "agent", "routed"] = "rag"
    max_tool_calls: int = Field(default=8, ge=1)  # agent and routed only
    retriever: RetrieverConfig | None = None
    llm: str
    k: int = Field(default=8, ge=1)
    max_evidence_chars: int = Field(default=24_000, ge=500)
    dataset: str  # relative to the config file

    @model_validator(mode="after")
    def _check_retriever(self) -> AnswerEvalConfig:
        if (self.retriever is None) != (self.mode == "no_retrieval"):
            raise ValueError("every mode but no_retrieval needs a retriever")
        return self

    @staticmethod
    def load(path: Path) -> tuple[AnswerEvalConfig, Path]:
        cfg = AnswerEvalConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        return cfg, path.resolve().parent


def answer_row(q: EvalQuestion, answer: Answer) -> dict[str, Any]:
    citations = [c for claim in answer.claims for c in claim.citations]
    passing = [(c.file_path, c.start_line, c.end_line) for c in citations if c.passed]
    shown = [(e.file_path, e.start_line, e.end_line) for e in answer.evidence]
    if answer.abstained:
        passing = []  # nothing was shown to the user
    return {
        "id": q.id,
        "category": q.category.value,
        "question": q.question,
        "answerable": q.answerable,
        "abstained": answer.abstained,
        "abstain_reason": answer.abstain_reason,
        "text": answer.text,
        "raw_text": answer.raw_text,
        "citations": [c.model_dump(mode="json") for c in citations],
        "claims_needing_support": sum(c.needs_support for c in answer.claims),
        "claims_supported": sum(c.needs_support and c.supported for c in answer.claims),
        "cited_gold": any(hits(c, g) for c in passing for g in q.gold_spans),
        "cited_gold_file": any(c[0] == g.file_path for c in passing for g in q.gold_spans),
        "evidence_has_gold": any(hits(e, g) for e in shown for g in q.gold_spans),
        "gold_coverage": mean([float(any(hits(c, g) for c in passing)) for g in q.gold_spans]),
        "llm_calls": answer.llm_calls,
        "tool_calls": [{"tool": t.tool, "args": t.args, "ok": t.ok} for t in answer.tool_calls],
        "route": answer.route,
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "latency_ms": answer.latency_ms,
        "cached": answer.cached,
    }


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _rate_mean(values: Sequence[float]) -> float | None:
    return round(mean(values), 4) if values else None


def answer_metrics(rows: Sequence[dict[str, Any]], mode: str) -> dict[str, Any]:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    statuses = Counter(c["status"] for r in rows for c in r["citations"])
    total = sum(statuses.values())
    verified = statuses[CitationStatus.VERIFIED.value]
    passing = verified + statuses[CitationStatus.LOCATION_ONLY.value]
    needing = sum(r["claims_needing_support"] for r in rows)
    answered = sum(not r["abstained"] for r in answerable)
    refused = sum(r["abstained"] for r in unanswerable)
    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "citations": total,
        "citations_by_status": {s.value: statuses[s.value] for s in CitationStatus},
        "citation_validity": _rate(passing, total),
        "symbol_verified_rate": _rate(verified, total),
        "claim_support_rate": _rate(sum(r["claims_supported"] for r in rows), needing),
        "answered_answerable": _rate(answered, len(answerable)),
        "abstained_unanswerable": _rate(refused, len(unanswerable)),
        "abstention_accuracy": _rate(answered + refused, len(rows)),
        "abstain_reasons": dict(Counter(r["abstain_reason"] for r in rows if r["abstained"])),
        "cited_gold": _rate(sum(r["cited_gold"] for r in answerable), len(answerable)),
        "cited_gold_file": _rate(sum(r["cited_gold_file"] for r in answerable), len(answerable)),
        "gold_coverage": _rate_mean([r["gold_coverage"] for r in answerable]),
        "gold_coverage_multi_hop": _rate_mean(
            [r["gold_coverage"] for r in answerable if r["category"] == "multi_hop"]
        ),
        "llm_calls_per_question": _rate_mean([r["llm_calls"] for r in rows]),
        "tool_calls_per_question": _rate_mean([len(r["tool_calls"]) for r in rows]),
        "tool_use": dict(Counter(t["tool"] for r in rows for t in r["tool_calls"])),
        "routes": dict(Counter(r["route"] for r in rows if r["route"])),
        "evidence_has_gold": None
        if mode == "no_retrieval"
        else _rate(sum(r["evidence_has_gold"] for r in answerable), len(answerable)),
    }


def run_answer_eval(
    cfg: AnswerEvalConfig,
    base_dir: Path,
    *,
    home: Path | None = None,
    results_root: Path | None = None,
    llm: LLM | None = None,
    agent_llm: LLM | None = None,
    embedder_factory: EmbedderFactory | None = None,
    limit: int | None = None,
    progress: bool = False,
) -> Path:
    dataset = load_dataset(base_dir / cfg.dataset)
    repo = resolve_repository(cfg.repo, cfg.rev, home)
    problems = validate_against_repo(dataset, repo)
    if problems:
        raise ValueError("dataset does not match repository:\n  " + "\n  ".join(problems))
    llm = llm or build_llm(cfg.llm, home)
    if cfg.mode in ("agent", "routed") and agent_llm is None:
        agent_llm = build_llm(cfg.llm, home, json_mode=True)
    context = None
    if embedder_factory is not None:

        def context() -> RetrieverContext:
            return RetrieverContext(home=home, embedder_factory=embedder_factory)

    answerer = build_answerer(
        repo,
        llm,
        retriever=None if cfg.retriever is None else (cfg.retriever.type, cfg.retriever.params),
        chunker_name=cfg.chunker,
        home=home,
        k=cfg.k,
        max_evidence_chars=cfg.max_evidence_chars,
        context=context,
    )
    if cfg.mode == "no_retrieval":
        ask = answerer.ask_without_retrieval
    elif cfg.mode == "rag":
        ask = answerer.ask
    else:
        assert agent_llm is not None
        build = build_agent if cfg.mode == "agent" else build_routed
        ask = build(
            answerer,
            agent_llm,
            home=home,
            chunker=cfg.chunker,
            max_tool_calls=cfg.max_tool_calls,
        ).ask
    questions = dataset.questions if limit is None else dataset.questions[:limit]
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    consecutive = 0
    for number, q in enumerate(questions, start=1):
        try:
            started = time.perf_counter()
            answer = ask(q.question)
            total_ms = round((time.perf_counter() - started) * 1000, 1)
        except LLMError as error:
            errors.append({"id": q.id, "error": str(error)})
            consecutive += 1
            if progress:
                print(f"[{number}/{len(questions)}] {q.id} ERROR {error}", flush=True)
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                break
            continue
        consecutive = 0
        rows.append({**answer_row(q, answer), "total_ms": total_ms})
        if progress:
            state = f"abstained ({answer.abstain_reason})" if answer.abstained else "answered"
            print(f"[{number}/{len(questions)}] {q.id} {state}", flush=True)

    live = [r["latency_ms"] for r in rows if not r["cached"]]
    total = [r["total_ms"] for r in rows if not r["cached"]]
    metrics = answer_metrics(rows, cfg.mode)
    metrics["errors"] = len(errors)
    metrics["complete"] = len(rows) == len(questions)
    metrics["usage"] = {
        "input_tokens": sum(r["input_tokens"] or 0 for r in rows),
        "output_tokens": sum(r["output_tokens"] or 0 for r in rows),
        "cached_responses": sum(r["cached"] for r in rows),
        "median_live_latency_ms": round(statistics.median(live), 1) if live else None,
        # retrieval, re-ranking, tools and model together; only for uncached questions
        "median_live_total_ms": round(statistics.median(total), 1) if total else None,
    }

    out_dir = new_run_dir((results_root or Path("results")) / cfg.name)
    snapshot = {
        "config": cfg.model_dump(),
        "commit": repo.indexed_commit,
        "dataset_sha256": dataset.sha256,
        "model_key": llm.model_key,
        "agent_model_key": agent_llm.model_key if agent_llm else None,
        "prompt_version": PROMPT_VERSION,
        "retriever_stats": answerer.retriever.stats,
        "limit": limit,
        "versions": versions(),
    }
    (out_dir / "config.json").write_text(json.dumps(snapshot, indent=2, sort_keys=True))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    (out_dir / "answers.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8"
    )
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2))
    (out_dir / "report.md").write_text(answer_report([(cfg.name, metrics)], rows), encoding="utf-8")
    return out_dir


_REPORT_ROWS = (
    "citation_validity",
    "symbol_verified_rate",
    "claim_support_rate",
    "answered_answerable",
    "abstained_unanswerable",
    "abstention_accuracy",
    "cited_gold",
    "cited_gold_file",
    "evidence_has_gold",
    "gold_coverage",
    "gold_coverage_multi_hop",
    "llm_calls_per_question",
    "tool_calls_per_question",
)


def answer_report(
    runs: Sequence[tuple[str, dict[str, Any]]], rows: Sequence[dict[str, Any]] = ()
) -> str:
    """One column per run; with ``rows``, also the questions worth reading."""

    def shown(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}"

    out = ["# Answer evaluation", ""]
    out.append("| metric | " + " | ".join(name for name, _ in runs) + " |")
    out.append("|---|" + "---|" * len(runs))
    for key in ("questions", "errors", "citations"):
        out.append(f"| {key} | " + " | ".join(str(m[key]) for _, m in runs) + " |")
    for key in _REPORT_ROWS:
        out.append(f"| {key} | " + " | ".join(shown(m[key]) for _, m in runs) + " |")
    for key in ("input_tokens", "output_tokens", "median_live_total_ms"):
        cells = " | ".join(str(m.get("usage", {}).get(key, "-")) for _, m in runs)
        out.append(f"| {key} | {cells} |")
    for status in CitationStatus:
        counts = " | ".join(str(m["citations_by_status"][status.value]) for _, m in runs)
        out.append(f"| citations: {status.value} | {counts} |")
    if any(not m["complete"] for _, m in runs):
        out += ["", "**INCOMPLETE RUN: some questions were not answered because of errors.**"]
    wrong = [r for r in rows if r["answerable"] == r["abstained"]]
    if rows:
        out += ["", f"## Wrong answer-or-refuse decisions: {len(wrong)}"]
        for r in wrong:
            kind = "refused" if r["abstained"] else "answered an unanswerable question"
            reason = f" ({r['abstain_reason']})" if r["abstain_reason"] else ""
            out.append(f"- **{r['id']}** {kind}{reason}: {r['question']}")
    return "\n".join(out) + "\n"


def _coverage_differences(run_dirs: Sequence[Path], names: Sequence[str]) -> str:
    """Gold coverage of each run against the first, question by question."""

    def load(run_dir: Path) -> dict[str, dict[str, Any]]:
        text = (run_dir / "answers.jsonl").read_text(encoding="utf-8")
        return {r["id"]: r for r in map(json.loads, text.splitlines())}

    base = load(run_dirs[0])
    lines = [
        f"## Gold coverage against {names[0]} (paired bootstrap; * = interval excludes zero)",
        "",
        "| run | all answerable | multi-hop |",
        "|---|---|---|",
    ]
    for name, run_dir in zip(names[1:], run_dirs[1:], strict=True):
        other = load(run_dir)
        shared = sorted(q for q in base if q in other and base[q]["answerable"])
        cells = []
        for subset in (shared, [q for q in shared if base[q]["category"] == "multi_hop"]):
            if not subset:
                cells.append("-")
                continue
            diffs = [other[q]["gold_coverage"] - base[q]["gold_coverage"] for q in subset]
            centre, low, high = paired_bootstrap(diffs)
            mark = " *" if low > 0 or high < 0 else ""
            cells.append(f"{centre:+.3f} [{low:+.3f}, {high:+.3f}]{mark} n={len(subset)}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def compare_answer_runs(run_dirs: Sequence[Path]) -> str:
    runs = []
    seen = set()
    for run_dir in run_dirs:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        seen.add((config["commit"], config["dataset_sha256"], config["limit"]))
        runs.append((config["config"]["name"], metrics))
    if len(seen) > 1:
        raise ValueError("runs are not comparable: different commit, dataset or limit")
    report = answer_report(runs)
    if len(run_dirs) > 1:
        report += "\n" + _coverage_differences(run_dirs, [name for name, _ in runs])
    return report
