"""HyDE for code: embed a *hypothetical answer* instead of (alongside) the question.

A question in English and the code that answers it look nothing alike. A language model writes
a short snippet that might implement the answer; that snippet is embedded like a document, and
its nearest chunks form one more ranked list for fusion. The snippet may well be wrong: only
its resemblance to real code is used, and it is never shown as evidence.
"""

from __future__ import annotations

import re
from typing import Any, Protocol

from codeatlas.core.models import Query, RetrievalResult
from codeatlas.llm.base import LLM
from codeatlas.retrieve.dense import DenseRetriever

# The prompt does not name the repository: the point is to resemble code, not to recall it.
HYDE_PROMPT = """Write a short Python snippet (one function or class with a docstring, at most
20 lines) that could plausibly be the code answering this question about a Python codebase.
Reply with code only.

Question: {question}"""
_FENCE = re.compile(r"^\s*```[A-Za-z]*\n?|\n?```\s*$")


class QueryRewriter(Protocol):
    model_key: str

    def rewrite(self, question: str) -> str: ...


class HydeRewriter:
    def __init__(self, llm: LLM) -> None:
        self._llm = llm
        self.model_key = llm.model_key

    def rewrite(self, question: str) -> str:
        text = self._llm.generate(HYDE_PROMPT.format(question=question)).text
        return _FENCE.sub("", text.strip()).strip() or question


class HydeRetriever:
    name = "hyde"

    def __init__(self, dense: DenseRetriever, rewriter: QueryRewriter) -> None:
        self._dense = dense
        self._rewriter = rewriter
        self.embeddings_computed = 0  # the chunk vectors belong to the dense retriever
        self.stats: dict[str, Any] = {"rewriter": rewriter.model_key}

    def retrieve(self, query: Query, k: int) -> list[RetrievalResult]:
        snippet = self._rewriter.rewrite(query.text)
        return self._dense.search(self._dense.embed_snippet(snippet), k, stage="hyde")
