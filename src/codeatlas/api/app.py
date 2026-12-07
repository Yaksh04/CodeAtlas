"""The HTTP interface: JSON for browsing, server-sent events while a question is answered.

The server is meant for one person on their own machine. It listens on the loopback address and,
because any web page can send requests to that address, it also:

* rejects requests whose ``Host`` is not local (DNS rebinding);
* accepts questions only as ``application/json``, which a page from another origin cannot send
  without a preflight that CORS refuses, so it cannot spend the model quota;
* never takes a repository address or a file path that the index does not already list.
"""

from __future__ import annotations

import json
import logging
import queue
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from codeatlas.api.library import Library, Mode, NotFound
from codeatlas.api.subgraph import answer_graph, neighbourhood
from codeatlas.core.models import ToolResult
from codeatlas.llm.base import LLMError
from codeatlas.retrieve.filters import check_filters

log = logging.getLogger(__name__)

LOCAL_HOSTS = ("127.0.0.1", "localhost")
DEV_ORIGINS = ("http://localhost:3000", "http://127.0.0.1:3000")  # `npm run dev`
MAX_QUESTION = 2000
TOOL_OUTPUT_CHARS = 4000


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repository: str = Field(max_length=200)
    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    mode: Mode = "rag"


def _event(kind: str, data: Any) -> str:
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n"


def _tool(result: ToolResult) -> dict[str, Any]:
    data = result.model_dump(mode="json")
    if len(data["output"]) > TOOL_OUTPUT_CHARS:
        data["output"] = data["output"][:TOOL_OUTPUT_CHARS] + "\n(shortened here)"
    return data


def create_app(
    library: Library,
    *,
    static_dir: Path | None = None,
    allowed_hosts: Sequence[str] = LOCAL_HOSTS,
    allowed_origins: Sequence[str] = DEV_ORIGINS,
) -> FastAPI:
    # One question at a time: the model, the embedder and the caches are not shared safely, and
    # a free model quota is better not spent in parallel.
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="codeatlas")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> Any:
        yield
        worker.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="CodeAtlas", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(allowed_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["content-type"],
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.exception_handler(NotFound)
    async def not_found(_: Request, error: NotFound) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.get("/api/repositories")
    def repositories() -> list[dict[str, Any]]:
        return [info.model_dump() for info in library.repositories()]

    @app.get("/api/repositories/{key}/files")
    def files(key: str) -> list[str]:
        return library.files(key)

    @app.get("/api/repositories/{key}/file")
    def file(key: str, path: str = Query(max_length=500)) -> dict[str, Any]:
        return library.file(key, path)

    @app.get("/api/repositories/{key}/search")
    def search(
        key: str,
        q: str = Query(min_length=1, max_length=MAX_QUESTION),
        k: int = Query(default=10, ge=1, le=50),
        path: str = Query(default="", max_length=500),
        kind: str = Query(default="", max_length=20),
        tests: str = Query(default="", max_length=20),
    ) -> list[dict[str, Any]]:
        library.files(key)  # a clear 404 before any work
        given = {"path": path, "kind": kind, "tests": tests}
        filters = {name: value for name, value in given.items() if value}
        try:
            check_filters(filters)
        except ValueError as problem:
            raise HTTPException(422, str(problem)) from None
        return worker.submit(library.search, key, q, k, "callers", filters).result()

    @app.get("/api/repositories/{key}/neighbours")
    def neighbours(key: str, node: str = Query(max_length=600)) -> dict[str, Any]:
        nodes, edges = library.graph(key)
        picture = neighbourhood(nodes, edges, node)
        if picture is None:
            raise HTTPException(404, "no such definition")
        return picture

    @app.get("/api/repositories/{key}/tour")
    def tour(key: str) -> dict[str, Any]:
        library.files(key)  # a clear 404 before any work
        return worker.submit(library.tour, key).result().model_dump(mode="json")

    @app.post("/api/ask")
    def ask(request: Request, body: AskRequest) -> StreamingResponse:
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type != "application/json":
            raise HTTPException(415, "send the question as application/json")
        library.files(body.repository)  # a clear 404 before the stream starts
        events: queue.Queue[str | None] = queue.Queue()

        def progress(kind: str, data: Any) -> None:
            if kind == "retrieval":
                payload: Any = library.describe_results(body.repository, data)
            elif kind == "tool":
                payload = _tool(data)
            else:
                payload = data
            events.put(_event(kind, payload))

        def work() -> None:
            try:
                events.put(_event("status", "reading the index"))
                answer = library.ask(body.repository, body.question, body.mode, progress)
                nodes, edges = library.graph(body.repository)
                citations = [c for claim in answer.claims for c in claim.citations]
                data = answer.model_dump(mode="json")
                data["retrieval"] = library.describe_results(body.repository, answer.retrieval)
                data["tool_calls"] = [_tool(call) for call in answer.tool_calls]
                data["graph"] = answer_graph(nodes, edges, answer.evidence, citations)
                events.put(_event("answer", data))
            except (LLMError, NotFound) as error:
                events.put(_event("error", str(error)))
            except Exception:  # the stream must end, and the page must learn that it failed
                log.exception("answering failed")
                events.put(_event("error", "answering failed; see the server's log"))
            finally:
                events.put(None)

        worker.submit(work)

        def stream() -> Iterator[str]:
            while (item := events.get()) is not None:
                yield item

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    if static_dir is not None:  # the built web interface, served from the same address
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="web")
    return app
