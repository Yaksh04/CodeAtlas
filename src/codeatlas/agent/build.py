"""Assemble the agent and router around an already built ``Answerer``."""

from __future__ import annotations

from pathlib import Path

from codeatlas.agent.loop import Agent
from codeatlas.agent.routed import RoutedAnswerer
from codeatlas.agent.tools import Toolbox
from codeatlas.answer.answerer import Answerer
from codeatlas.index.pipeline import open_store
from codeatlas.ingest.chunker import get_chunker
from codeatlas.llm.base import LLM


def build_toolbox(
    answerer: Answerer,
    home: Path | None = None,
    chunker: str = "ast",
    *,
    line_history: bool = False,
    search_filters: bool = False,
) -> Toolbox:
    with open_store(answerer.repo, get_chunker(chunker), home) as store:
        nodes = list(store.iter_nodes())
        edges = list(store.iter_edges())
    return Toolbox(
        answerer.repo,
        answerer.retriever,
        answerer.chunks,
        nodes,
        edges,
        answerer.source,
        line_history=line_history,
        search_filters=search_filters,
    )


def build_agent(
    answerer: Answerer,
    llm: LLM,
    *,
    home: Path | None = None,
    chunker: str = "ast",
    max_tool_calls: int = 8,
    line_history: bool = False,
    search_filters: bool = False,
) -> Agent:
    toolbox = build_toolbox(
        answerer, home, chunker, line_history=line_history, search_filters=search_filters
    )
    return Agent(llm, toolbox, answerer.verifier, max_tool_calls=max_tool_calls)


def build_routed(
    answerer: Answerer,
    llm: LLM,
    *,
    home: Path | None = None,
    chunker: str = "ast",
    max_tool_calls: int = 8,
    line_history: bool = False,
    search_filters: bool = False,
) -> RoutedAnswerer:
    """``llm`` drives the agent; the single-pass routes use the answerer's own model."""
    agent = build_agent(
        answerer,
        llm,
        home=home,
        chunker=chunker,
        max_tool_calls=max_tool_calls,
        line_history=line_history,
        search_filters=search_filters,
    )
    return RoutedAnswerer(answerer, agent, agent.toolbox)
