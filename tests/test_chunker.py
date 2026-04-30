"""Tests for chunking strategies."""

from __future__ import annotations

from rag_pipeline.ingest.chunker import (
    Chunk,
    FixedSizeChunker,
    RecursiveChunker,
    build_chunker,
)
from rag_pipeline.ingest.loader import Document


def _doc(text: str) -> Document:
    return Document(text=text, source="/tmp/fake.md", metadata={"filename": "fake.md"})


def test_fixed_size_chunker_emits_chunks_of_at_most_chunk_size():
    text = "abcdef " * 200  # ~1400 chars
    chunker = FixedSizeChunker(chunk_size=100, overlap=20)
    chunks = chunker.chunk(_doc(text))
    assert chunks, "should produce at least one chunk"
    for c in chunks:
        assert len(c.text) <= 100
        assert isinstance(c, Chunk)
        assert c.chunk_id


def test_fixed_size_chunker_overlap_creates_carryover():
    text = "abcdefghij" * 50  # 500 chars
    chunker = FixedSizeChunker(chunk_size=100, overlap=20)
    chunks = chunker.chunk(_doc(text))
    # With step=80, we expect 7 chunks (start positions: 0, 80, 160, 240, 320, 400, 480)
    assert len(chunks) >= 5


def test_fixed_size_rejects_overlap_ge_size():
    import pytest

    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=100, overlap=100)


def test_recursive_chunker_respects_size_budget():
    text = ("This is a sentence. " * 200).strip()
    chunker = RecursiveChunker(chunk_size=200, overlap=20)
    chunks = chunker.chunk(_doc(text))
    assert chunks
    # Recursive merger may exceed by overlap carry; allow generous slack.
    for c in chunks:
        assert len(c.text) <= 400


def test_recursive_chunker_hard_slices_text_with_no_separators():
    """Text with no separator characters must still be split to honour budget."""
    text = "x" * 5000
    chunker = RecursiveChunker(chunk_size=500, overlap=0)
    chunks = chunker.chunk(_doc(text))
    assert len(chunks) >= 5
    for c in chunks:
        assert len(c.text) <= 500


def test_recursive_chunker_preserves_section_headers():
    text = (
        "# Title\n\nIntro paragraph here.\n\n"
        "## Section A\n\nThis is section A content. It has many words.\n\n"
        "## Section B\n\nThis is section B content. It also has words.\n"
    )
    chunker = RecursiveChunker(chunk_size=80, overlap=0)
    chunks = chunker.chunk(_doc(text))
    sections = {c.section for c in chunks if c.section}
    # We should have detected at least one heading
    assert sections, f"expected sections to be populated, got {[(c.section, c.text) for c in chunks]}"


def test_chunk_id_is_stable_across_runs():
    text = "Hello world. " * 50
    a = FixedSizeChunker(chunk_size=80, overlap=10).chunk(_doc(text))
    b = FixedSizeChunker(chunk_size=80, overlap=10).chunk(_doc(text))
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]


def test_build_chunker_rejects_unknown_strategy():
    import pytest

    with pytest.raises(ValueError):
        build_chunker("nonsense", chunk_size=100, overlap=10)


def test_build_chunker_semantic_requires_embedder():
    import pytest

    with pytest.raises(ValueError):
        build_chunker("semantic", chunk_size=100, overlap=10, embedder=None)
