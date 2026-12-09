"""Parse an answer into sentences ("claims") and the ``[path:start-end]`` citations on them.

Accepted forms: ``[a/b.py:10-20]``, ``[a.py:7]``, ``[a.py:1-2, b.py:3-4]``, ``[a.py:1-2, 8-9]``
(the path carries over), with optional backticks. Anything else in brackets is ordinary text.
The Unicode citation delimiters ``【...】`` are also accepted; the reference syntax is identical.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_BRACKET = re.compile(
    r"(?:(?P<ascii>\[)|【)(?P<inner>[^\[\]【】\n]*:\d+[^\[\]【】\n]*)(?(ascii)\]|】)"
)
_REF = re.compile(
    r"^(?:(?P<path>[^\s:,;]+\.\w+)\s*:\s*)?(?P<start>\d+)(?:\s*[-–]\s*(?P<end>\d+))?$"
)
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
_SLOT = "\x00"
# A sentence ends after . ! ? or after a citation, when a new sentence visibly starts.
_BOUNDARY = re.compile(rf"(?:(?<=[.!?])|(?<={_SLOT}))\s+(?=[A-Z`*])")
_ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|etc|vs)\.$", re.I)
_LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d+[.)]|#{1,6})\s+")

_BACKTICKED = re.compile(r"`([^`\n]+)`")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_CODE_LIKE = re.compile(
    r"\b(?:"
    r"[A-Za-z_][A-Za-z0-9_.]*(?=\(\))"  # name()
    r"|[A-Za-z0-9]*_[A-Za-z0-9_.]*[A-Za-z0-9_]"  # snake_case
    r"|_+[A-Za-z][A-Za-z0-9_]*"  # _private
    r"|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+"  # CamelCase
    r"|[a-z]+(?:[A-Z][a-z0-9]+)+"  # camelCase
    r")"
)
_FILE_SUFFIXES = (".py", ".md", ".txt", ".toml", ".json", ".yaml", ".yml", ".html", ".js")


@dataclass(frozen=True)
class ParsedCitation:
    file_path: str
    start_line: int
    end_line: int


@dataclass
class ParsedClaim:
    start: int  # offsets of the sentence in the answer text
    end: int
    text: str  # without citation brackets
    citations: list[ParsedCitation] = field(default_factory=list)
    brackets: list[tuple[int, int]] = field(default_factory=list)  # offsets of citation groups
    symbols: list[str] = field(default_factory=list)


def parse_bracket(inner: str) -> list[ParsedCitation]:
    """Citations in one bracket's contents, or [] if it is not entirely a citation."""
    found: list[ParsedCitation] = []
    path: str | None = None
    for part in re.split(r"[,;]", inner.replace("`", "")):
        match = _REF.match(part.strip())
        if match is None:
            return []
        path = match["path"] or path
        if path is None:
            return []
        start = int(match["start"])
        found.append(ParsedCitation(path, start, int(match["end"] or start)))
    return found


def mentioned_symbols(text: str) -> list[str]:
    """Code names a sentence talks about: backticked identifiers and code-shaped words.

    A dotted name counts by its last part (``self.url_map`` -> ``url_map``). File names are not
    symbols.
    """
    candidates: list[str] = []
    for span in _BACKTICKED.findall(text):
        span = span.strip().lstrip("@")
        if "/" in span or span.endswith(_FILE_SUFFIXES):
            continue
        match = _NAME.match(span)  # `foo(x, y)` -> foo; `"a b"` -> nothing
        # `cookie-session` is a string value, not a symbol called `cookie`
        if match and not span[match.end() :].startswith("-"):
            candidates.append(match.group())
    plain = _BACKTICKED.sub(" ", text)
    candidates += [
        word
        for word in _CODE_LIKE.findall(plain)
        if "/" not in word and not word.endswith(_FILE_SUFFIXES)
    ]
    names = [c.rstrip(".").split(".")[-1] for c in candidates]
    return list(dict.fromkeys(n for n in names if n.strip("_")))  # `__` is no name


def _sentences(line: str) -> list[tuple[int, int]]:
    """Offsets of the sentences in one line; citation brackets stay with their sentence."""
    masked = _BRACKET.sub(lambda m: _SLOT * len(m.group()), line)
    spans, start = [], 0
    for boundary in _BOUNDARY.finditer(masked):
        before = masked[start : boundary.start()]
        # "text. [cite]" continues the sentence; "e.g. Foo" is not a sentence end.
        if _ABBREVIATION.search(before):
            continue
        spans.append((start, boundary.start()))
        start = boundary.end()
    spans.append((start, len(line)))
    return spans


def parse_answer(text: str) -> list[ParsedClaim]:
    """Every sentence outside fenced code blocks, in order. Offsets index into ``text``."""
    visible = _FENCE.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)
    claims: list[ParsedClaim] = []
    offset = 0
    for line in visible.split("\n"):
        marker = _LIST_MARKER.match(line)
        skip = marker.end() if marker else 0
        for start, end in _sentences(line[skip:]):
            sentence = line[skip + start : skip + end]
            if not sentence.strip():
                continue
            claim = ParsedClaim(start=offset + skip + start, end=offset + skip + end, text="")
            for match in _BRACKET.finditer(sentence):
                parsed = parse_bracket(match.group("inner"))
                if parsed:
                    claim.citations += parsed
                    claim.brackets.append((claim.start + match.start(), claim.start + match.end()))
            plain = _BRACKET.sub(
                lambda m: "" if parse_bracket(m.group("inner")) else m.group(), sentence
            )
            claim.text = re.sub(r"\s+([.,;!?])", r"\1", " ".join(plain.split()))
            claim.symbols = mentioned_symbols(claim.text)
            # A line holding only citations supports the sentence before it.
            if claims and claim.citations and not claim.text.strip(" .,;"):
                claims[-1].citations += claim.citations
                claims[-1].brackets += claim.brackets
                claims[-1].end = claim.end
                continue
            claims.append(claim)
        offset += len(line) + 1
    return claims
