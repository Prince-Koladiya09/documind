from app.core.config import ChunkerCfg
from app.embeddings.hashing import HashingEmbedder
from app.ingestion.chunkers import FixedChunker, RecursiveChunker, SemanticChunker, make_chunker

TEXT = " ".join(f"Sentence number {i} talks about topic {i % 3}." for i in range(80))


def test_fixed_chunker_windows_and_overlap():
    ch = FixedChunker(size=50, overlap=10)  # 200-char window, 160-char step
    parts = ch.split_text(TEXT)
    assert len(parts) > 1
    assert all(len(p) <= 200 for p in parts)
    assert parts[0][160:] == parts[1][:40]  # overlap of 40 chars


def test_fixed_short_text_single_chunk():
    assert FixedChunker(100, 0).split_text("short") == ["short"]


def test_recursive_respects_size_and_covers_text():
    ch = RecursiveChunker(size=50, overlap=10)
    parts = ch.split_text(TEXT)
    assert len(parts) > 1
    assert all(len(p) <= 50 * 4 + 40 + 5 for p in parts)
    joined = " ".join(parts)
    for i in (0, 40, 79):
        assert f"Sentence number {i} " in joined


def test_recursive_handles_unbroken_text():
    parts = RecursiveChunker(size=10, overlap=0).split_text("x" * 500)
    assert len(parts) >= 12 and all(len(p) <= 40 for p in parts)


def test_semantic_chunker_splits_on_topic_shift():
    text = (
        "Cats purr and sleep all day. Cats chase mice at night. Cats groom their fur often. Cats love warm sun. "
        "Quantum computers use qubits. Qubits can be in superposition. Quantum gates manipulate qubits. "
        "Entanglement links qubits together."
    )
    parts = SemanticChunker(HashingEmbedder(), size=800, breakpoint_percentile=80).split_text(text)
    assert len(parts) >= 2


def test_chunk_pages_keeps_page_and_metadata():
    chunks = RecursiveChunker(50, 0).chunk_pages("d1", "doc.pdf", [(1, TEXT), (2, ""), (3, "Hello world.")])
    assert {c.page for c in chunks} == {1, 3}
    c = chunks[0]
    assert c.doc_id == "d1" and c.title == "doc.pdf" and c.strategy == "recursive" and c.token_count > 0
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_make_chunker_factory():
    assert make_chunker(ChunkerCfg(type="fixed")).strategy == "fixed"
    assert make_chunker(ChunkerCfg(type="semantic"), HashingEmbedder()).strategy == "semantic"
    try:
        make_chunker(ChunkerCfg(type="semantic"))
    except ValueError:
        return
    raise AssertionError("semantic without embedder should raise")
