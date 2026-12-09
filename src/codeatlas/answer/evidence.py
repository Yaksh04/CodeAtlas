"""Shared, locally validated answer contract over source spans actually shown to a model."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from codeatlas.core.models import Citation, Claim
from codeatlas.verify.checker import CitationVerifier, SourceAtCommit
from codeatlas.verify.citations import ParsedCitation, parse_answer

CONTRACT_VERSION = "evidence-ids-v1"
ANSWER_CONTRACT = """Answer contract: evidence-ids-v1.
Return one JSON object, without Markdown fences:
{"claims": [{"text": "One factual sentence naming the relevant code.", "evidence_ids": ["E1"]}]}
Use one claim per factual sentence. Every claim must select the evidence IDs that support it.
Use only IDs assigned by the backend to excerpts you have actually seen. Never invent an ID.
Do not write citation brackets, file/line citations, or evidence IDs inside the claim text;
the backend will resolve evidence_ids into source links and verify them.
Write code identifiers in backticks. Omit claims the shown evidence cannot support.
If the shown evidence cannot answer the question, return {"claims": [], "abstain": true}.
"""


def json_object(text: str) -> dict[str, Any]:
    """Accept a complete object, optionally in one JSON fence; reject trailing instructions."""
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.S)
    if fence:
        text = fence[1]

    def invalid_constant(value: str) -> Any:
        raise ValueError(f"invalid JSON constant {value}")

    value = json.loads(text, parse_constant=invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("answer must be a JSON object")
    return value


class EvidenceRegistry:
    """Request-scoped IDs reuse the existing immutable Citation span identity."""

    def __init__(self, spans: Sequence[Citation] = ()) -> None:
        self.by_id: dict[str, Citation] = {}
        self._ids: dict[Citation, str] = {}
        self._scope: tuple[str, str] | None = None
        self.register(spans)

    @property
    def spans(self) -> list[Citation]:
        return list(self.by_id.values())

    def register(self, spans: Sequence[Citation]) -> list[str]:
        ids = []
        for span in spans:
            scope = (span.repository_id, span.commit)
            if self._scope is not None and scope != self._scope:
                raise ValueError("evidence must belong to one repository and commit")
            self._scope = scope
            if span not in self._ids:
                key = f"E{len(self.by_id) + 1}"
                self._ids[span] = key
                self.by_id[key] = span
            ids.append(self._ids[span])
        return ids

    def label(self, output: str, spans: Sequence[Citation]) -> str:
        ids = self.register(spans)
        catalog = "\n".join(
            f"{key}: {span.file_path} lines {span.start_line}-{span.end_line}"
            for key, span in zip(ids, spans, strict=True)
        )
        return (
            f"Evidence IDs for source excerpts in this output:\n{catalog}\n\n{output}"
            if ids
            else output
        )

    def context(self, source: SourceAtCommit) -> str:
        """Repair may see only the source ranges already shown, at the same pinned commit."""
        blocks = []
        for key, span in self.by_id.items():
            lines = source.lines(span.file_path)
            if lines is None:
                continue
            body = "\n".join(
                f"{i}| {lines[i - 1]}"
                for i in range(span.start_line, min(span.end_line, len(lines)) + 1)
            )
            blocks.append(
                f"{key}: {span.file_path} lines {span.start_line}-{span.end_line}\n{body}"
            )
        return "\n\n".join(blocks)


@dataclass
class ResolvedAnswer:
    claims: list[Claim] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    abstained: bool = False


def resolve_answer(
    raw: str, registry: EvidenceRegistry, verifier: CitationVerifier
) -> ResolvedAnswer:
    result = ResolvedAnswer()
    if raw.strip().strip("`*. \n") == "INSUFFICIENT_EVIDENCE":
        result.abstained = True
        return result
    try:
        value = json_object(raw)
    except (ValueError, TypeError):
        result.issues.append("malformed answer: expected the claims/evidence_ids JSON object")
        return result
    if set(value) - {"claims", "abstain"} or not isinstance(value.get("claims"), list):
        result.issues.append("malformed answer contract: expected claims and optional abstain")
        return result
    if "abstain" in value and not isinstance(value["abstain"], bool):
        result.issues.append("malformed abstention flag")
        return result
    if value.get("abstain") is True:
        if value["claims"]:
            result.issues.append("answer both abstains and makes claims")
        else:
            result.abstained = True
        return result
    if not value["claims"]:
        result.issues.append("missing factual claims and evidence references")
    for index, item in enumerate(value["claims"], 1):
        prefix = f"claim {index}"
        if not isinstance(item, dict) or set(item) != {"text", "evidence_ids"}:
            result.issues.append(f"{prefix}: missing or malformed evidence references")
            continue
        text, ids = item["text"], item["evidence_ids"]
        if not isinstance(text, str) or not text.strip() or not isinstance(ids, list):
            result.issues.append(f"{prefix}: malformed text or evidence references")
            continue
        parsed = parse_answer(text)
        if not parsed or any(p.citations for p in parsed) or "```" in text:
            result.issues.append(
                f"{prefix}: use evidence_ids instead of inline citations or code blocks"
            )
            continue
        spans = []
        if not ids:
            result.issues.append(f"{prefix}: missing evidence references")
        for key in ids:
            if not isinstance(key, str) or not re.fullmatch(r"E[1-9]\d*", key):
                result.issues.append(f"{prefix}: malformed evidence ID")
            elif key not in registry.by_id:
                result.issues.append(f"{prefix}: {key} was not shown to the model")
            elif registry.by_id[key] not in spans:
                spans.append(registry.by_id[key])
        # Each sentence must independently pass the existing verifier. No new evidence is chosen.
        for sentence in parsed:
            checked = [
                verifier.verify(
                    ParsedCitation(s.file_path, s.start_line, s.end_line),
                    sentence.symbols,
                    registry.spans,
                )
                for s in spans
            ]
            passing = [c for c in checked if c.passed]
            result.claims.append(
                Claim(
                    text=sentence.text,
                    symbols=sentence.symbols,
                    citations=checked,
                    needs_support=True,
                    supported=bool(passing),
                )
            )
            if any(not c.passed for c in checked):
                result.issues.append(f"{prefix}: evidence failed source or symbol verification")
            if passing:
                citations = " ".join(
                    f"[{c.file_path}:{c.start_line}-{c.end_line}]" for c in passing
                )
                body = sentence.text.rstrip()
                ending = body[-1] if body[-1] in ".!?" else ""
                body = body[:-1] if ending else body
                result.lines.append(f"{body} {citations}{ending}")
            else:
                result.issues.append(f"{prefix}: no verified evidence reference")
    return result
