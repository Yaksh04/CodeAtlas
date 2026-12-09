"""Command line entry point (``codeatlas <command>``):

index, chunks, graph, search, ask, eval, eval-answers, eval-graph, eval-router,
eval-localization,
serve, eval-faithfulness, tour, eval-tour, review.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from codeatlas.agent.build import build_agent, build_routed
from codeatlas.answer.build import build_answerer
from codeatlas.core.models import EdgeType, Query
from codeatlas.core.paths import data_home
from codeatlas.eval.answers import AnswerEvalConfig, compare_answer_runs, run_answer_eval
from codeatlas.eval.compare import comparison_report
from codeatlas.eval.dataset import load_dataset, validate_against_repo
from codeatlas.eval.edges import edge_precision, load_edge_labels
from codeatlas.eval.faithfulness import agreement, run_faithfulness, write_sample
from codeatlas.eval.judge_control import run_control
from codeatlas.eval.localization import (
    LocalizationConfig,
    load_instances,
    run_localization,
)
from codeatlas.eval.review import (
    edge_sheet,
    fill_labels,
    label_sheet,
    question_sheet,
    read_sheet,
    spot_check,
    summarise,
)
from codeatlas.eval.routing import from_dataset, load_router_questions, routing_report
from codeatlas.eval.runner import EvalConfig, run_eval
from codeatlas.eval.tour import run_tour_eval
from codeatlas.index.incremental import update_index
from codeatlas.index.pipeline import build_index, index_exists, index_path, open_store
from codeatlas.ingest.chunker import get_chunker
from codeatlas.ingest.git import GitError
from codeatlas.ingest.repo import resolve_repository
from codeatlas.llm.base import LLMError
from codeatlas.llm.factory import build_llm
from codeatlas.retrieve.factory import RetrieverContext, build_retriever, retriever_entry
from codeatlas.retrieve.filters import FILTERS, KINDS, TESTS
from codeatlas.retrieve.filters import search as filtered_search
from codeatlas.tours.cache import load_tour, save_tour, tour_from_index
from codeatlas.tours.narrate import narrate
from codeatlas.tours.render import to_markdown
from codeatlas.verify.checker import CitationVerifier, SourceAtCommit

RETRIEVERS = ["bm25", "dense", "hybrid", "callers"]


def _add_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("source", help="GitHub URL or path to a local git repository")
    p.add_argument("--rev", default=None, help="commit/tag/branch to index (default: HEAD)")
    p.add_argument("--chunker", choices=["ast", "fixed"], default="ast")
    p.add_argument("--home", type=Path, default=None, help="data dir (default: ~/.codeatlas)")


def cmd_index(args: argparse.Namespace) -> int:
    repo = resolve_repository(args.source, args.rev, args.home)
    chunker = get_chunker(args.chunker)
    update = None
    if args.from_rev is None:
        stats = build_index(repo, chunker, args.home, history=not args.no_history)
    else:
        old = resolve_repository(args.source, args.from_rev, args.home).indexed_commit
        try:
            update = update_index(repo, old, chunker, args.home)
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        stats = update.index
    print(f"repo      {repo.id} @ {repo.indexed_commit[:12]}")
    if update is not None:
        print(
            f"updated   from {old[:12]}: {len(update.parsed)} file(s) parsed, "
            f"{update.reused} reused, {len(update.deleted)} deleted, "
            f"{update.blamed} blamed, {update.commits_added} new commit(s)"
        )
        print(f"changes   {update.new_chunks} new chunk(s), {update.removed_chunks} removed")
    print(f"index     {index_path(repo, chunker, args.home)}")
    print(f"files     {stats.files}  (with syntax errors: {stats.files_with_syntax_errors})")
    print(f"chunks    {stats.chunks}  {stats.chunks_by_kind}")
    print(f"graph     {stats.nodes} nodes")
    for kind, count in stats.edges.items():
        print(f"          {count:>6}  {kind}")
    if stats.commits:
        print(f"history   {stats.commits} commit(s)")
    print(f"time      {stats.seconds}s")
    return 0


def _ensure_index(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    repo = resolve_repository(args.source, args.rev, args.home)
    chunker = get_chunker(args.chunker)
    if not index_exists(repo, chunker, args.home):
        build_index(repo, chunker, args.home)
    return repo, chunker


def cmd_chunks(args: argparse.Namespace) -> int:
    repo, chunker = _ensure_index(args)
    with open_store(repo, chunker, args.home) as store:
        chunks = store.chunks_in_file(args.file)
    if not chunks:
        print(f"no chunks for {args.file}")
        return 1
    for c in chunks:
        part = f" part {c.part_index + 1}/{c.part_count}" if c.part_count > 1 else ""
        print(f"{c.start_line:>5}-{c.end_line:<5} {c.kind.value:<12} {c.qualified_name}{part}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    kind, params = retriever_entry(args.retriever)
    if args.config is not None:  # the retriever (and chunker) of an eval config
        cfg, _ = EvalConfig.load(args.config)
        kind, params, args.chunker = cfg.retriever.type, cfg.retriever.params, cfg.chunker
    repo, chunker = _ensure_index(args)
    with open_store(repo, chunker, args.home) as store:
        chunks = {c.id: c for c in store.iter_chunks()}
        edges = list(store.iter_edges())
    retriever = build_retriever(
        kind, params, chunks.values(), RetrieverContext(home=args.home, edges=edges)
    )
    filters = {name: value for name in FILTERS if (value := getattr(args, name))}
    query = Query(text=args.query, repo_id=repo.id, filters=filters)
    for r in filtered_search(retriever, chunks, query, args.k):
        c = chunks[r.chunk_id]
        print(
            f"{r.rank:>2}  {r.score:8.4f}  {c.file_path}:{c.start_line}-{c.end_line}  "
            f"{c.kind.value} {c.qualified_name}"
        )
        if args.explain:
            for step in r.provenance:
                source = ""
                if step.from_chunk_id:
                    source = f"  via {step.via_edge} of {chunks[step.from_chunk_id].qualified_name}"
                print(f"      {step.stage:<10} {step.score:8.4f}{source}")
    return 0


def cmd_graph(args: argparse.Namespace) -> int:
    repo, chunker = _ensure_index(args)
    with open_store(repo, chunker, args.home) as store:
        nodes = store.find_nodes(args.name)
        if not nodes:
            print(f"no definition named {args.name}")
            return 1

        def describe(node_id: str | None) -> str:
            node = store.get_node(node_id) if node_id else None
            return f"{node.qualified_name}" if node else "?"

        for node in nodes:
            print(
                f"{node.kind.value} {node.qualified_name}  "
                f"{node.file_path}:{node.start_line}-{node.end_line}"
            )
            for title, edges, other in (
                ("called by", store.edges_to(node.id, EdgeType.CALLS), "src"),
                ("calls", store.edges_from(node.id, EdgeType.CALLS), "dst"),
                ("inherits from", store.edges_from(node.id, EdgeType.INHERITS), "dst"),
                ("subclasses", store.edges_to(node.id, EdgeType.INHERITS), "src"),
            ):
                known = [e for e in edges if e.dst is not None]
                unknown = len(edges) - len(known)
                if not edges:
                    continue
                print(f"  {title}:")
                for e in known:
                    name = describe(e.src if other == "src" else e.dst)
                    print(
                        f"    {e.confidence.value:<10} {name}   "
                        f"({e.evidence_file}:{e.evidence_line})"
                    )
                if unknown:
                    print(f"    + {unknown} unresolved (external or unknown targets)")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    repo = resolve_repository(args.source, args.rev, args.home)
    with build_llm(args.model, args.home) as llm:
        answerer = build_answerer(
            repo, llm, retriever=retriever_entry(args.retriever), home=args.home, k=args.k
        )
        if args.mode == "rag":
            answer = answerer.ask(args.question)
        else:
            build = build_agent if args.mode == "agent" else build_routed
            with build_llm(args.model, args.home, json_mode=True) as agent_llm:
                answer = build(
                    answerer,
                    agent_llm,
                    home=args.home,
                    max_tool_calls=args.max_tool_calls,
                    line_history=True,
                    search_filters=True,
                ).ask(args.question)
    if answer.route:
        print(f"route      {answer.route}")
    for number, call in enumerate(answer.tool_calls, start=1):
        shown = ", ".join(f"{k}={v!r}" for k, v in call.args.items())
        status = f"{len(call.spans)} excerpt(s)" if call.ok else f"failed: {call.error}"
        print(f"step {number}     {call.tool}({shown}) -> {status}")
    if answer.tool_calls or answer.route:
        print()
    print(answer.text)
    citations = [c for claim in answer.claims for c in claim.citations]
    passed = sum(c.passed for c in citations)
    print()
    print(f"commit     {repo.indexed_commit[:12]}")
    print(f"citations  {passed} of {len(citations)} passed the checks")
    for c in citations:
        if not c.passed:
            print(f"  rejected {c.file_path}:{c.start_line}-{c.end_line}  {c.status.value}")
    if answer.abstained:
        print(f"abstained  ({answer.abstain_reason}); closest code found:")
        for e in answer.evidence[:3]:
            print(f"  {e.file_path}:{e.start_line}-{e.end_line}")
    cached = " (cached)" if answer.cached else f", {answer.latency_ms / 1000:.1f}s"
    print(
        f"model      {answer.model.split('|')[0]}, {answer.llm_calls} call(s), "
        f"{answer.input_tokens} in / {answer.output_tokens} out tokens{cached}"
    )
    if args.trace:
        args.trace.write_text(answer.model_dump_json(indent=2), encoding="utf-8")
        print(f"trace      {args.trace}")
    return 0


def cmd_eval_answers(args: argparse.Namespace) -> int:
    runs = []
    for path in args.config:
        cfg, base_dir = AnswerEvalConfig.load(path)
        if args.dataset is not None:
            cfg = cfg.model_copy(update={"dataset": str(args.dataset.resolve())})
        print(f"== {cfg.name}", flush=True)
        out = run_answer_eval(
            cfg,
            base_dir,
            home=args.home,
            results_root=args.results_dir,
            limit=args.limit,
            progress=True,
        )
        runs.append(out)
        if len(args.config) == 1:
            print((out / "report.md").read_text(encoding="utf-8"))
        print(f"results written to {out}")
    if len(runs) > 1:
        report = compare_answer_runs(runs)
        target = (args.results_dir or Path("results")) / f"answers-comparison-{runs[-1].name}.md"
        target.write_text(report, encoding="utf-8")
        print()
        print(report)
        print(f"comparison written to {target}")
    return 0


def cmd_eval_graph(args: argparse.Namespace) -> int:
    meta, labels = load_edge_labels(args.labels)
    repo = resolve_repository(meta["repo"], meta["commit"], args.home)
    chunker = get_chunker("ast")
    if not index_exists(repo, chunker, args.home):
        build_index(repo, chunker, args.home)
    with open_store(repo, chunker, args.home) as store:
        report = edge_precision(labels, store.iter_edges())
    print(f"labelled by: {meta.get('labelled_by', 'unknown')}")
    print(f"{'stratum':28} {'correct':>9} {'precision':>9}  {'95% interval':14} missing")
    for stratum, row in report.items():
        low, high = row["interval_95"]
        precision = "-" if row["precision"] is None else f"{row['precision']:.3f}"
        print(
            f"{stratum:28} {row['correct']:>4}/{row['checked']:<4} {precision:>9}  "
            f"{low:.2f} - {high:.2f}    {row['missing']}"
        )
    return 0


def cmd_eval_router(args: argparse.Namespace) -> int:
    if not args.questions and not args.dataset:
        print("error: give --questions and/or --dataset", file=sys.stderr)
        return 2
    for path in args.questions:
        print(routing_report(path.name, load_router_questions(path)))
    for path in args.dataset:
        print(routing_report(f"{path.name} (categories)", from_dataset(path)))
    return 0


def cmd_eval_faithfulness(args: argparse.Namespace) -> int:
    if args.agreement is not None:
        print(json.dumps(agreement(args.agreement), indent=2))
        return 0
    if args.control is not None:
        with build_llm(args.judge, args.home, json_mode=True) as judge:
            print(json.dumps(run_control(args.control, judge), indent=2))
        return 0
    if not (args.answers and args.repo and args.rev):
        print(
            "error: give --answers, --repo and --rev (or --agreement, or --control)",
            file=sys.stderr,
        )
        return 2
    repo = resolve_repository(args.repo, args.rev, args.home)
    source = SourceAtCommit(Path(repo.local_path), repo.indexed_commit)
    with build_llm(args.judge, args.home, json_mode=True) as judge:
        out = run_faithfulness(args.answers, source, judge, results_root=args.results_dir)
    print((out / "metrics.json").read_text())
    print(f"results written to {out}")
    if args.sample:
        print(f"for a person to label: {write_sample(out, args.sample)}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:  # optional extra: the rest of the program works without a web server installed
        import uvicorn

        from codeatlas.api.app import create_app
        from codeatlas.api.library import Library
    except ImportError as error:
        print(f'error: {error}; install with: pip install -e ".[api,dense]"', file=sys.stderr)
        return 2
    home = args.home or data_home()
    web = args.web or home / "web-dist"
    if not (web / "index.html").is_file():
        if args.web is not None:
            print(f"error: no index.html in {web}", file=sys.stderr)
            return 2
        print("the web page has not been built (python scripts/web.py build); serving the API only")
        web = None
    library = Library(home, llm_spec=args.model)
    found = library.repositories()
    for info in found:
        print(f"index      {info.key}  ({info.chunks} chunks)")
    if not found:
        print("no indexes yet: run `codeatlas index <repository>` first")
    print(f"open       http://127.0.0.1:{args.port}")
    app = create_app(library, static_dir=web)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def cmd_tour(args: argparse.Namespace) -> int:
    repo, chunker = _ensure_index(args)
    directory = index_path(repo, chunker, args.home)
    stored = load_tour(directory)
    # a narrated tour is kept unless a new one is asked for
    if stored is not None and not (args.narrate or args.rebuild):
        tour = stored
    else:
        tour = tour_from_index(directory, repo)
        if args.narrate:
            source = SourceAtCommit(Path(repo.local_path), repo.indexed_commit)
            with open_store(repo, chunker, args.home) as store:
                verifier = CitationVerifier(source, store.iter_nodes())
            with build_llm(args.model, args.home, json_mode=True) as llm:
                tour = narrate(
                    tour,
                    llm,
                    source,
                    verifier,
                    progress=lambda message: print(message, file=sys.stderr, flush=True),
                )
        save_tour(directory, tour)
    text = tour.model_dump_json(indent=2) if args.json else to_markdown(tour)
    if args.out is None:
        print(text)
    else:
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"tour written to {args.out}")
    for note in tour.notes:
        print(f"note: {note}", file=sys.stderr)
    return 0


def cmd_eval_tour(args: argparse.Namespace) -> int:
    for path in args.flows:
        try:
            out = run_tour_eval(path, home=args.home, results_root=args.results_dir)
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print((out / "report.md").read_text(encoding="utf-8"))
        print(f"results written to {out}")
    return 0


def _read_sample(judged_dir: Path) -> list[dict[str, str]]:
    text = (judged_dir / "human_sample.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def cmd_review(args: argparse.Namespace) -> int:
    if args.check is not None and args.sample is not None:
        marks = read_sheet(args.check.read_text(encoding="utf-8"))
        try:
            rows = fill_labels(marks, _read_sample(args.sample))
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        (args.sample / "human_sample.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n"
        )
        unclear = sorted(i for i, m in marks.items() if m in ("unmarked", "both"))
        print(json.dumps({**agreement(args.sample), "without_one_mark": unclear}, indent=2))
        return 0
    if args.check is not None:
        labels = load_edge_labels(args.edges)[1] if args.edges else None
        marks = read_sheet(args.check.read_text(encoding="utf-8"))
        print(json.dumps(summarise(marks, labels), indent=2))
        return 0
    chosen = [a for a in (args.dataset, args.edges, args.sample) if a is not None]
    if len(chosen) != 1 or args.out is None:
        print(
            "error: give --out with one of --dataset, --edges or --sample (or --check)",
            file=sys.stderr,
        )
        return 2
    if args.out.exists():
        print(f"error: {args.out} exists; it may hold someone's marks", file=sys.stderr)
        return 2
    if args.sample is not None:
        text = label_sheet(_read_sample(args.sample))
    elif args.dataset is not None:
        dataset = load_dataset(args.dataset)
        repo = resolve_repository(dataset.meta.repo, dataset.meta.commit, args.home)
        problems = validate_against_repo(dataset, repo)
        if problems:
            print("error: " + "; ".join(problems[:5]), file=sys.stderr)
            return 2
        source = SourceAtCommit(Path(repo.local_path), repo.indexed_commit)
        only = None
        if args.spot_check:
            picked = spot_check(len(dataset.questions), args.spot_check, args.seed)
            only = {dataset.questions[i].id for i in picked}
        text = question_sheet(dataset, source, only)
    else:
        meta, labels = load_edge_labels(args.edges)
        repo = resolve_repository(meta["repo"], meta["commit"], args.home)
        chunker = get_chunker("ast")
        if not index_exists(repo, chunker, args.home):
            build_index(repo, chunker, args.home)
        with open_store(repo, chunker, args.home) as store:
            nodes = {n.id: n for n in store.iter_nodes()}
        source = SourceAtCommit(Path(repo.local_path), repo.indexed_commit)
        only_edges = None
        if args.spot_check:
            only_edges = {i + 1 for i in spot_check(len(labels), args.spot_check, args.seed)}
        text = edge_sheet(labels, nodes, source, only_edges)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"sheet written to {args.out}")
    return 0


def cmd_eval_localization(args: argparse.Namespace) -> int:
    out = run_localization(
        LocalizationConfig.load(args.config),
        load_instances(args.instances),
        home=args.home,
        results_root=args.results_dir,
        progress=lambda message: print(message, flush=True),
    )
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"results written to {out}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    runs = []
    for path in args.config:
        cfg, base_dir = EvalConfig.load(path)
        if args.dataset is not None:  # absolute, so it is not resolved against the config dir
            cfg = cfg.model_copy(update={"dataset": str(args.dataset.resolve())})
        out = run_eval(cfg, base_dir, home=args.home, results_root=args.results_dir)
        runs.append(out)
        if len(args.config) == 1:
            print((out / "report.md").read_text(encoding="utf-8"))
        print(f"results written to {out}")
    if len(runs) > 1:
        report = comparison_report(runs)
        root = args.results_dir or Path("results")
        target = root / f"comparison-{runs[-1].name}.md"
        target.write_text(report, encoding="utf-8")
        print()
        print(report)
        print(f"comparison written to {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="codeatlas")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="parse and index a repository at one commit")
    _add_source_args(p)
    p.add_argument(
        "--from",
        dest="from_rev",
        default=None,
        help="update the existing index of this earlier commit instead of rebuilding",
    )
    p.add_argument("--no-history", action="store_true", help="skip git blame and the commit log")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("chunks", help="list the chunks of one file")
    _add_source_args(p)
    p.add_argument("file", help="repo-relative path, e.g. src/flask/app.py")
    p.set_defaults(func=cmd_chunks)

    p = sub.add_parser("search", help="search an indexed repository")
    _add_source_args(p)
    p.add_argument("--retriever", choices=RETRIEVERS, default="bm25")
    p.add_argument(
        "--config", type=Path, default=None, help="use the retriever of this eval config"
    )
    p.add_argument("--explain", action="store_true", help="show how each result was found")
    p.add_argument("--path", default=None, help="only this file or folder")
    p.add_argument("--kind", choices=KINDS, default=None, help="only this kind of code")
    p.add_argument("--tests", choices=TESTS, default=None, help="leave out tests, or only them")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=10)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("graph", help="show what a function or class calls and is called by")
    _add_source_args(p)
    p.add_argument("name", help="e.g. Scaffold.route or flask.cli.locate_app")
    p.set_defaults(func=cmd_graph)

    p = sub.add_parser("ask", help="ask a question; the answer's citations are checked")
    p.add_argument("source", help="GitHub URL or path to a local git repository")
    p.add_argument("question")
    p.add_argument("--rev", default=None, help="commit/tag/branch (default: HEAD)")
    p.add_argument("--home", type=Path, default=None, help="data dir (default: ~/.codeatlas)")
    p.add_argument(
        "--retriever",
        choices=RETRIEVERS,
        default="callers",
        help="callers: hybrid, with call sites first for 'who calls X' questions",
    )
    p.add_argument("--model", default=None, help="provider:model (default: LLM_PROVIDER or gemini)")
    p.add_argument("-k", type=int, default=8, help="chunks shown to the model")
    p.add_argument(
        "--mode",
        choices=["rag", "agent", "routed"],
        default="rag",
        help="rag: one search; agent: explores with tools; routed: chooses per question",
    )
    p.add_argument("--max-tool-calls", type=int, default=8)
    p.add_argument("--trace", type=Path, default=None, help="write the full record as JSON")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval-answers", help="evaluate answers: citations and abstention")
    p.add_argument("--config", type=Path, nargs="+", required=True)
    p.add_argument("--limit", type=int, default=None, help="only the first N questions")
    p.add_argument("--dataset", type=Path, default=None, help="override the configs' dataset")
    p.add_argument("--home", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.set_defaults(func=cmd_eval_answers)

    p = sub.add_parser("eval-graph", help="graph edge precision against hand-checked labels")
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--home", type=Path, default=None)
    p.set_defaults(func=cmd_eval_graph)

    p = sub.add_parser("eval-router", help="how often the router picks the expected route")
    p.add_argument("--questions", type=Path, nargs="*", default=[])
    p.add_argument("--dataset", type=Path, nargs="*", default=[])
    p.set_defaults(func=cmd_eval_router)

    p = sub.add_parser(
        "eval-faithfulness", help="do the cited lines show what each answer sentence says?"
    )
    p.add_argument("--answers", type=Path, help="an answer run folder (holds answers.jsonl)")
    p.add_argument("--repo", help="the repository those answers are about")
    p.add_argument("--rev", help="and the commit")
    p.add_argument("--judge", default=None, help="provider:model (default: LLM_PROVIDER or gemini)")
    p.add_argument("--sample", type=int, default=0, help="also draw N sentences for a person")
    p.add_argument("--agreement", type=Path, help="compare a person's labels with the judge's")
    p.add_argument(
        "--control", type=Path, help="judge a judged run's sentences against the wrong code"
    )
    p.add_argument("--home", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.set_defaults(func=cmd_eval_faithfulness)

    p = sub.add_parser("tour", help="a guided tour of a repository, built from its code graph")
    _add_source_args(p)
    p.add_argument(
        "--narrate", action="store_true", help="let the model word it (uses the model quota)"
    )
    p.add_argument("--rebuild", action="store_true", help="replace a stored tour")
    p.add_argument("--model", default=None, help="provider:model (default: LLM_PROVIDER or gemini)")
    p.add_argument("--out", type=Path, default=None, help="write to a file instead of the screen")
    p.add_argument("--json", action="store_true", help="the full record instead of Markdown")
    p.set_defaults(func=cmd_tour)

    p = sub.add_parser("eval-tour", help="do tours show a repository's main flows?")
    p.add_argument("--flows", type=Path, nargs="+", required=True)
    p.add_argument("--home", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.set_defaults(func=cmd_eval_tour)

    p = sub.add_parser(
        "review", help="sheets for checking questions, edge labels and faithfulness by hand"
    )
    p.add_argument("--dataset", type=Path, help="make a sheet for these questions")
    p.add_argument("--edges", type=Path, help="make a sheet for these edge labels")
    p.add_argument(
        "--sample", type=Path, help="a judged run folder: sheet for its faithfulness sample"
    )
    p.add_argument(
        "--spot-check",
        type=int,
        default=0,
        metavar="N",
        help="with --dataset or --edges: only N items, chosen at random (report it as N of M)",
    )
    p.add_argument("--seed", type=int, default=0, help="for --spot-check")
    p.add_argument("--out", type=Path, help="where to write the new sheet")
    p.add_argument("--check", type=Path, help="count the marks on a filled-in sheet")
    p.add_argument("--home", type=Path, default=None)
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("serve", help="the web interface, on this machine only")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--home", type=Path, default=None, help="data dir (default: ~/.codeatlas)")
    p.add_argument("--web", type=Path, default=None, help="folder with the built web page")
    p.add_argument("--model", default=None, help="provider:model (default: LLM_PROVIDER or gemini)")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser(
        "eval-localization", help="find the file an issue's fix changed (SWE-bench style)"
    )
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--instances", type=Path, required=True, help="JSONL of benchmark instances")
    p.add_argument("--home", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.set_defaults(func=cmd_eval_localization)

    p = sub.add_parser("eval", help="run retriever configs against a dataset")
    p.add_argument(
        "--config", type=Path, nargs="+", required=True, help="several print an ablation table"
    )
    p.add_argument("--dataset", type=Path, default=None, help="override the configs' dataset")
    p.add_argument("--home", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.set_defaults(func=cmd_eval)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (LLMError, GitError) as error:  # a bad address or revision, or no model
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
