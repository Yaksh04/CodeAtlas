"""Runs the real default embedding model (downloads ~130 MB the first time).

Skipped unless CODEATLAS_RUN_MODEL_TESTS=1.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from codeatlas.index.embedder import DEFAULT_EMBEDDER, SentenceTransformerEmbedder

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def embedder() -> SentenceTransformerEmbedder:
    if os.environ.get("CODEATLAS_RUN_MODEL_TESTS") != "1":
        pytest.skip("set CODEATLAS_RUN_MODEL_TESTS=1 to run the real model")
    return SentenceTransformerEmbedder(DEFAULT_EMBEDDER)


def test_vectors_are_normalized_and_semantically_ordered(
    embedder: SentenceTransformerEmbedder,
) -> None:
    documents = embedder.embed_documents(
        [
            "def save_record(conn, record):\n    conn.execute('INSERT INTO records', record)",
            "def render_button(color):\n    return f'<button style={color}>'",
        ]
    )
    assert documents.dtype == np.float32 and documents.shape == (2, 384)
    assert np.allclose(np.linalg.norm(documents, axis=1), 1.0, atol=1e-5)
    query = embedder.embed_query("how is a row written to the database?")
    assert query.shape == (384,)
    assert documents[0] @ query > documents[1] @ query


def test_counts_texts_longer_than_the_model_reads(embedder: SentenceTransformerEmbedder) -> None:
    assert embedder.count_truncated(["short", "word " * 2000]) == 1
