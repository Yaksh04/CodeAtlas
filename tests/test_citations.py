"""Citation parsing and verification, including fabricated citations."""

from __future__ import annotations

from pathlib import Path

import pytest

from codeatlas.core.models import Citation, CitationStatus, Repository
from codeatlas.index.pipeline import build_index, open_store
from codeatlas.ingest.chunker import AstChunker
from codeatlas.verify.checker import CitationVerifier, SourceAtCommit
from codeatlas.verify.citations import (
    ParsedCitation,
    mentioned_symbols,
    parse_answer,
    parse_bracket,
)

C = ParsedCitation


@pytest.mark.parametrize(
    ("inner", "expected"),
    [
        ("a/b.py:10-20", [C("a/b.py", 10, 20)]),
        ("a.py:7", [C("a.py", 7, 7)]),
        ("`a.py:1-2`", [C("a.py", 1, 2)]),
        ("a.py:1–2", [C("a.py", 1, 2)]),
        ("a.py:1-2, b.py:3-4", [C("a.py", 1, 2), C("b.py", 3, 4)]),
        ("a.py:1-2, 8-9; 12", [C("a.py", 1, 2), C("a.py", 8, 9), C("a.py", 12, 12)]),
        ("a.py:9-2", [C("a.py", 9, 2)]),  # parsed; the verifier rejects it
        ("note: 5", []),
        ("1:2", []),
        ("a.py:1-2, and more", []),
    ],
)
def test_parse_bracket(inner: str, expected: list[ParsedCitation]) -> None:
    assert parse_bracket(inner) == expected


def test_sentences_keep_their_citations() -> None:
    text = (
        "`route` calls `add_url_rule` [a.py:1-2]. It returns the function. [a.py:3]\n"
        "Next, e.g. Flask does more [b.py:4] Then `done` runs."
    )
    claims = parse_answer(text)
    assert [(c.text, [x.start_line for x in c.citations]) for c in claims] == [
        ("`route` calls `add_url_rule`.", [1]),
        ("It returns the function.", [3]),
        ("Next, e.g. Flask does more", [4]),
        ("Then `done` runs.", []),
    ]
    for claim in claims:
        for start, end in claim.brackets:
            assert text[start] == "[" and text[end - 1] == "]"


def test_validate_password_answer_with_unicode_citation() -> None:
    # Exact final content from the reported Groq answer (1059 input / 182 output tokens).
    text = (
        "`validate_password` simply checks whether the supplied plaintext password is exactly "
        "equal to the stored plaintext password and returns the Boolean result of that "
        "comparison【utils/validators.py:4-6】."
    )
    (claim,) = parse_answer(text)
    assert claim.citations == [C("utils/validators.py", 4, 6)]
    assert claim.symbols == ["validate_password"]
    ((start, end),) = claim.brackets
    assert text[start:end] == "【utils/validators.py:4-6】"
    assert claim.text.endswith("comparison.")


def test_lists_citation_only_lines_and_code_blocks() -> None:
    text = (
        "How it works:\n- First `a` runs.\n[x.py:1]\n2. Second.[x.py:2]\n"
        "```python\ncall(thing)  # [fake.py:99]\n```\nDone."
    )
    claims = parse_answer(text)
    assert [(c.text, [x.start_line for x in c.citations]) for c in claims] == [
        ("How it works:", []),
        ("First `a` runs.", [1]),
        ("Second.", [2]),
        ("Done.", []),
    ]


def test_non_citation_brackets_stay_in_the_text() -> None:
    (claim,) = parse_answer("The `x` list[int] value [see notes] is used.")
    assert claim.citations == [] and "[see notes]" in claim.text


def test_mentioned_symbols() -> None:
    text = (
        "The `SecureCookieSessionInterface` calls self.get_signing_serializer() using "
        "`app.secret_key` in sessions.py, see `src/flask/app.py` and wsgi_app. HTTP and JSON "
        "URLs are fine; `@setupmethod` too, and `foo(x, y)`."
    )
    assert mentioned_symbols(text) == [
        "SecureCookieSessionInterface",
        "secret_key",
        "setupmethod",
        "foo",
        "get_signing_serializer",
        "wsgi_app",
    ]
    assert mentioned_symbols("It returns the response to the client.") == []


def test_hyphenated_strings_and_bare_underscores_are_not_symbols() -> None:
    text = "The salt is `cookie-session`; `__` separates keys; `salt` is used."
    assert mentioned_symbols(text) == ["salt"]


# ------------------------------------------------------------------ verifier


@pytest.fixture
def verifier(sample_repo: Repository, home: Path) -> CitationVerifier:
    build_index(sample_repo, AstChunker(), home)
    with open_store(sample_repo, AstChunker(), home) as store:
        nodes = list(store.iter_nodes())
    source = SourceAtCommit(Path(sample_repo.local_path), sample_repo.indexed_commit)
    return CitationVerifier(source, nodes)


def shown(file: str, start: int, end: int) -> Citation:
    return Citation(repository_id="r", commit="c", file_path=file, start_line=start, end_line=end)


EVIDENCE = [shown("pkg/auth.py", 4, 6), shown("pkg/auth.py", 14, 19)]


@pytest.mark.parametrize(
    ("citation", "symbols", "status"),
    [
        (C("pkg/auth.py", 4, 6), ["validate_token"], CitationStatus.VERIFIED),
        (C("pkg/auth.py", 6, 6), ["count"], CitationStatus.VERIFIED),
        (C("pkg/auth.py", 6, 6), ["validate_token"], CitationStatus.VERIFIED),  # enclosing def
        (C("pkg/auth.py", 19, 19), ["HTTPAuthMiddleware"], CitationStatus.VERIFIED),
        (C("pkg/auth.py", 4, 6), [], CitationStatus.LOCATION_ONLY),
        (C("pkg/auth.py", 4, 6), ["open_database"], CitationStatus.SYMBOL_MISSING),
        (C("pkg/auth.py", 6, 6), ["valid"], CitationStatus.SYMBOL_MISSING),  # whole words only
        (C("pkg/auth.py", 9, 11), ["getUserById"], CitationStatus.OUTSIDE_EVIDENCE),
        (C("pkg/auth.py", 1, 999), [], CitationStatus.BAD_RANGE),
        (C("pkg/auth.py", 0, 2), [], CitationStatus.BAD_RANGE),
        (C("pkg/auth.py", 6, 4), [], CitationStatus.BAD_RANGE),
        (C("pkg/invented.py", 1, 2), [], CitationStatus.BAD_FILE),
        (C("auth.py", 4, 6), [], CitationStatus.BAD_FILE),  # path must be exact
        (C("pkg/auth.py\nHEAD:x.py", 1, 2), [], CitationStatus.BAD_FILE),
    ],
)
def test_verification_statuses(
    verifier: CitationVerifier,
    citation: ParsedCitation,
    symbols: list[str],
    status: CitationStatus,
) -> None:
    assert verifier.verify(citation, symbols, EVIDENCE).status is status


def test_without_evidence_the_shown_lines_check_is_skipped(verifier: CitationVerifier) -> None:
    result = verifier.verify(C("pkg/auth.py", 9, 11), ["getUserById"], None)
    assert result.status is CitationStatus.VERIFIED and result.passed
    assert result.found_symbols == ["getUserById"]


def test_empty_evidence_rejects_everything(verifier: CitationVerifier) -> None:
    result = verifier.verify(C("pkg/auth.py", 4, 6), [], [])
    assert result.status is CitationStatus.OUTSIDE_EVIDENCE and not result.passed
