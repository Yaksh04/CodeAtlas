"""Question -> retrieval -> evidence -> model -> verified answer.

The user only ever sees citations that passed the checks. A sentence that names code or cites
something but has no passing citation is marked ``[unverified]``; if nothing in the answer
passes, the system abstains instead of showing it.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from codeatlas.answer.prompt import (
    INSUFFICIENT,
    format_excerpt,
    no_retrieval_prompt,
    rag_prompt,
)
from codeatlas.core.models import (
    Answer,
    Chunk,
    Citation,
    Claim,
    Query,
    Repository,
    RetrievalResult,
    ToolResult,
    VerifiedCitation,
)
from codeatlas.llm.base import LLM
from codeatlas.retrieve.base import Retriever
from codeatlas.verify.checker import CitationVerifier, SourceAtCommit
from codeatlas.verify.citations import ParsedClaim, parse_answer

# Called while a question is being answered, so an interface can show the work as it
# happens: ("retrieval", results), ("tool", ToolResult) or ("route", name).
Progress = Callable[[str, Any], None]

ABSTAIN_MESSAGE = "I could not verify an answer to this from the indexed repository."
UNVERIFIED = "[unverified]"


def render_citation(citation: VerifiedCitation) -> str:
    if citation.start_line == citation.end_line:
        return f"[{citation.file_path}:{citation.start_line}]"
    return f"[{citation.file_path}:{citation.start_line}-{citation.end_line}]"


def verify_text(
    text: str, verifier: CitationVerifier, evidence: Sequence[Citation] | None
) -> tuple[str, list[Claim]]:
    """Check every citation in ``text``. Returns the cleaned text and the claims."""
    claims: list[Claim] = []
    edits: list[tuple[int, int, str]] = []
    for parsed in parse_answer(text):
        checked = [verifier.verify(c, parsed.symbols, evidence) for c in parsed.citations]
        claim = Claim(
            text=parsed.text,
            symbols=parsed.symbols,
            citations=checked,
            needs_support=bool(checked or parsed.symbols)
            and not parsed.text.rstrip().endswith(":"),  # a lead-in such as "It works so:"
            supported=any(c.passed for c in checked),
        )
        claims.append(claim)
        edits += _claim_edits(text, parsed, claim)
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text, claims


def _claim_edits(text: str, parsed: ParsedClaim, claim: Claim) -> list[tuple[int, int, str]]:
    """Rewrite each citation group with only its passing citations; mark unsupported claims."""
    edits = []
    position = 0
    for start, end in parsed.brackets:
        # The citations of a bracket are consecutive in the claim, in reading order.
        count = len(re.split(r"[,;]", text[start + 1 : end - 1]))
        kept = [c for c in claim.citations[position : position + count] if c.passed]
        position += count
        if len(kept) < count:
            if not kept and start > 0 and text[start - 1] == " ":
                start -= 1
            edits.append((start, end, " ".join(render_citation(c) for c in kept)))
    if claim.needs_support and not claim.supported:
        at = parsed.start + len(text[parsed.start : parsed.end].rstrip())
        # If the sentence ends in a removed bracket, put the mark after it.
        edits.append((at, at, f" {UNVERIFIED}"))
    return edits


def finish_answer(
    raw_text: str,
    evidence: Sequence[Citation] | None,
    verifier: CitationVerifier,
    **fields: Any,
) -> Answer:
    """Turn what a model wrote into an ``Answer``: verify, filter, or abstain. Every strategy
    (single pass, graph references, agent) ends here, so they are judged identically."""
    raw = raw_text.strip()
    reason = None
    claims: list[Claim] = []
    if raw.strip("`*. \n").startswith(INSUFFICIENT):
        reason, text = "model", ABSTAIN_MESSAGE
    else:
        text, claims = verify_text(raw, verifier, evidence)
        if not any(claim.supported for claim in claims):
            reason, text = "unverifiable", ABSTAIN_MESSAGE
    return Answer(
        text=text,
        raw_text=raw_text,
        abstained=reason is not None,
        abstain_reason=reason,
        claims=claims,
        evidence=list(evidence or []),
        **fields,
    )


class Answerer:
    def __init__(
        self,
        repo: Repository,
        retriever: Retriever,
        chunks: Mapping[str, Chunk],
        llm: LLM,
        verifier: CitationVerifier,
        source: SourceAtCommit,
        *,
        k: int = 8,
        max_evidence_chars: int = 24_000,
    ) -> None:
        self.repo = repo
        self.retriever = retriever
        self.chunks = chunks
        self.llm = llm
        self.verifier = verifier
        self.source = source
        self.k = k
        self.max_evidence_chars = max_evidence_chars

    def gather_evidence(
        self, results: Sequence[RetrievalResult]
    ) -> tuple[list[Citation], list[str]]:
        """Excerpts in rank order until the character budget is used up. Text comes from git, so
        the line numbers shown are exactly the ones citations are checked against."""
        evidence: list[Citation] = []
        excerpts: list[str] = []
        used = 0
        for result in results:
            chunk = self.chunks[result.chunk_id]
            lines = self.source.lines(chunk.file_path)
            if lines is None:
                continue
            selected = lines[chunk.start_line - 1 : chunk.end_line]
            excerpt = format_excerpt(
                chunk.file_path, chunk.start_line, chunk.qualified_name, selected
            )
            while len(excerpt) > self.max_evidence_chars - used and len(selected) > 1 and not used:
                selected = selected[: max(1, len(selected) * 3 // 4)]  # one huge chunk: cut it
                excerpt = format_excerpt(
                    chunk.file_path, chunk.start_line, chunk.qualified_name, selected
                )
            if used and used + len(excerpt) > self.max_evidence_chars:
                continue  # a shorter, lower-ranked chunk may still fit
            used += len(excerpt)
            excerpts.append(excerpt)
            evidence.append(
                Citation(
                    repository_id=self.repo.id,
                    commit=self.repo.indexed_commit,
                    file_path=chunk.file_path,
                    start_line=chunk.start_line,
                    end_line=chunk.start_line + len(selected) - 1,
                )
            )
        return evidence, excerpts

    def ask(self, question: str, progress: Progress | None = None) -> Answer:
        results = self.retriever.retrieve(Query(text=question, repo_id=self.repo.id), self.k)
        if progress:
            progress("retrieval", list(results))
        evidence, excerpts = self.gather_evidence(results)
        if not excerpts:
            return Answer(
                question=question,
                text=ABSTAIN_MESSAGE,
                raw_text="",
                abstained=True,
                abstain_reason="no_evidence",
                retrieval=list(results),
                model=self.llm.model_key,
            )
        return self.answer_from_prompt(
            question, rag_prompt(question, excerpts), evidence, retrieval=list(results)
        )

    def ask_without_retrieval(self, question: str) -> Answer:
        """The control: the model answers from memory. Citations are still checked against the
        repository, but there is no evidence they could be restricted to."""
        prompt = no_retrieval_prompt(
            question, self.repo.url or self.repo.id, self.repo.indexed_commit
        )
        return self.answer_from_prompt(question, prompt, None)

    def answer_from_prompt(
        self,
        question: str,
        prompt: str,
        evidence: list[Citation] | None,
        *,
        retrieval: list[RetrievalResult] | None = None,
        tool_calls: list[ToolResult] | None = None,
    ) -> Answer:
        """One model call over a prepared prompt, then verification."""
        started = time.perf_counter()
        response = self.llm.generate(prompt)
        latency_ms = (time.perf_counter() - started) * 1000
        return finish_answer(
            response.text,
            evidence,
            self.verifier,
            question=question,
            retrieval=retrieval or [],
            tool_calls=tool_calls or [],
            llm_calls=1,
            model=self.llm.model_key,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=round(latency_ms, 1),
            cached=response.cached,
        )
