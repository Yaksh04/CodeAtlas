"""The routed system: pick the cheapest strategy that suits the question."""

from __future__ import annotations

from codeatlas.agent.loop import Agent
from codeatlas.agent.router import Route, route_question
from codeatlas.agent.tools import Toolbox
from codeatlas.answer.answerer import Answerer, Progress
from codeatlas.answer.evidence import EvidenceRegistry
from codeatlas.answer.prompt import rag_prompt
from codeatlas.core.models import Answer, Citation, ToolResult
from codeatlas.verify.citations import mentioned_symbols


class RoutedAnswerer:
    def __init__(self, answerer: Answerer, agent: Agent, toolbox: Toolbox) -> None:
        self.answerer = answerer
        self.agent = agent
        self.toolbox = toolbox

    def ask(self, question: str, progress: Progress | None = None) -> Answer:
        route = route_question(question).route
        if progress:
            progress("route", route.value)
        if route in (Route.FLOW, Route.HISTORY):
            answer = self.agent.ask(question, progress)
        elif route is Route.REFERENCES:
            answer = self._references(question, progress) or self.answerer.ask(question, progress)
        else:
            answer = self.answerer.ask(question, progress)
        return answer.model_copy(update={"route": route.value})

    def _references(self, question: str, progress: Progress | None) -> Answer | None:
        """Call sites from the graph for the names in the question, then one model call.
        None when the graph knows nothing about them (fall back to retrieval)."""
        results: list[ToolResult] = []
        for symbol in mentioned_symbols(question)[:3]:
            result = self.toolbox.call("find_references", {"symbol": symbol})
            if result.ok and result.spans:
                results.append(result)
        if not results:
            return None
        if progress:
            for result in results:
                progress("tool", result)
        evidence: list[Citation] = [span for r in results for span in r.spans]
        registry = EvidenceRegistry(evidence)
        prompt = rag_prompt(question, [registry.label(r.output, r.spans) for r in results])
        return self.answerer.answer_from_prompt(
            question, prompt, evidence, tool_calls=results, registry=registry
        )
