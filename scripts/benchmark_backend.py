"""Run the same pinned questions against CodeAtlas's BM25 and HTTP answer modes."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient

from codeatlas.agent.loop import AGENT_PROMPT_VERSION
from codeatlas.answer.prompt import PROMPT_VERSION
from codeatlas.api.app import create_app
from codeatlas.api.library import EVIDENCE_CHUNKS, Library
from codeatlas.eval.dataset import GoldSpan
from codeatlas.eval.metrics import first_hit_rank, recall_at_k
from codeatlas.index.embedder import DEFAULT_EMBEDDER
from codeatlas.index.pipeline import build_index, index_exists
from codeatlas.ingest.chunker import get_chunker
from codeatlas.ingest.repo import resolve_repository
from codeatlas.llm.factory import DEFAULT_LLM, build_llm

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "backend_queries.yaml"
MODES = ("bm25", "rag", "agent", "routed")
PASSING = {"verified", "location_only"}


def spans(items: list[dict[str, Any]]) -> list[tuple[str, int, int]]:
    return [(item["file_path"], item["start_line"], item["end_line"]) for item in items]


def coverage(items: list[dict[str, Any]], gold: list[GoldSpan]) -> float:
    return recall_at_k(spans(items), gold, len(items))


def answer_output(
    client: TestClient, key: str, case: dict[str, Any], mode: str, gold: list[GoldSpan]
) -> dict[str, Any]:
    response = client.post(
        "/api/ask", json={"repository": key, "question": case["question"], "mode": mode}
    )
    response.raise_for_status()
    if not response.headers["content-type"].startswith("text/event-stream"):
        raise ValueError("expected an event stream from /api/ask")
    events = []
    for event in response.text.strip().split("\n\n"):
        kind, data = event.split("\n", 1)
        events.append({"event": kind.removeprefix("event: "), "data": json.loads(data[6:])})

    terminal = events[-1]
    row: dict[str, Any] = {"events": events, "status": terminal["event"]}
    if terminal["event"] == "error":
        return row
    if terminal["event"] != "answer":
        raise ValueError("stream ended without answer or error")
    answer = terminal["data"]
    citations = [citation for claim in answer["claims"] for citation in claim["citations"]]
    passing = [citation for citation in citations if citation["status"] in PASSING]
    row.update(
        source_coverage=coverage(answer["evidence"], gold),
        citation_coverage=0.0 if answer["abstained"] else coverage(passing, gold),
        citations=len(citations),
        passing_citations=len(passing),
    )
    if "symbol" in case:
        row["requested_tool_called"] = any(
            call["tool"] == "go_to_definition"
            and call["ok"]
            and call["args"].get("symbol") == case["symbol"]
            for call in answer["tool_calls"]
        )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True, type=Path, help="benchmark-only cache and index")
    parser.add_argument("--checkout", type=Path, help="local clone of the pinned repository")
    parser.add_argument("--model", default=DEFAULT_LLM)
    parser.add_argument("--out", required=True, type=Path, help="where to save the JSONL trace")
    dataset = yaml.safe_load(DATASET.read_text(encoding="utf-8"))
    parser.add_argument("--type", choices=sorted({case["type"] for case in dataset["questions"]}))
    args = parser.parse_args()
    repo = resolve_repository(str(args.checkout or dataset["repo"]), dataset["rev"], args.home)
    chunker = get_chunker("ast")
    if not index_exists(repo, chunker, args.home):
        print(f"Indexing {repo.indexed_commit}", flush=True)
        build_index(repo, chunker, args.home)
    mode = "rag"
    library = Library(
        args.home,
        llm_factory=lambda structured: build_llm(
            args.model, args.home / "model-runs" / mode, json_mode=structured
        ),
    )
    with TestClient(create_app(library), base_url="http://localhost") as client:
        (repository,) = client.get("/api/repositories").raise_for_status().json()
        key = repository["key"]
        print("Warming BM25 and the production hybrid/callers retriever", flush=True)
        library.search(key, "Flask", retriever="bm25")
        client.get(f"/api/repositories/{key}/search", params={"q": "Flask"}).raise_for_status()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "date": datetime.now().astimezone().isoformat(),
            "repo": dataset["repo"],
            "commit": repo.indexed_commit,
            "chunks": repository["chunks"],
            "indexed_files": repository["files"],
            "model": args.model,
            "prompt_versions": {"rag": PROMPT_VERSION, "agent": AGENT_PROMPT_VERSION},
            "embedder": DEFAULT_EMBEDDER.model_dump(),
            "bm25_k": EVIDENCE_CHUNKS,
            "packages": {
                package: version(package)
                for package in ("fastapi", "faiss-cpu", "sentence-transformers", "torch")
            },
        }
        with args.out.open("w", encoding="utf-8") as output:
            print(json.dumps({"_meta": meta}), file=output, flush=True)
            for case in dataset["questions"]:
                if args.type is not None and case["type"] != args.type:
                    continue
                gold = [
                    GoldSpan(file_path=path, start_line=start, end_line=end)
                    for path, start, end in case["gold"]
                ]
                for mode in MODES:
                    started = time.perf_counter()
                    if mode == "bm25":
                        results = library.search(
                            key, case["question"], EVIDENCE_CHUNKS, retriever=mode
                        )
                        result = {
                            "status": "results",
                            "results": results,
                            "source_coverage": coverage(results, gold),
                            "first_hit_rank": first_hit_rank(spans(results), gold),
                        }
                    else:
                        result = answer_output(client, key, case, mode, gold)
                    result.update(
                        id=case["id"],
                        type=case["type"],
                        question=case["question"],
                        mode=mode,
                        elapsed_ms=round(1000 * (time.perf_counter() - started), 2),
                    )
                    print(json.dumps(result), file=output, flush=True)
                    print(f"{case['id']} {mode}: {result['status']}", flush=True)


if __name__ == "__main__":
    main()
