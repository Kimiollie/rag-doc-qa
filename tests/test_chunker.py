"""Tests for ragqa/chunker.py. No PDFs and no API needed."""
import pytest

from ragqa.chunker import chunk_pages, chunk_text

TEN_WORDS = "one two three four five six seven eight nine ten"


def test_small_example():
    assert chunk_text(TEN_WORDS, size=4, overlap=2) == [
        "one two three four",
        "three four five six",
        "five six seven eight",
        "seven eight nine ten",
    ]


def test_overlap_with_real_settings():
    text = " ".join(f"w{i}" for i in range(1000))
    chunks = chunk_text(text, size=150, overlap=30)
    for before, after in zip(chunks, chunks[1:]):
        assert before.split()[-30:] == after.split()[:30]


def test_no_chunk_too_long_and_no_words_lost():
    words = [f"w{i}" for i in range(1000)]
    chunks = chunk_text(" ".join(words), size=150, overlap=30)
    assert all(len(chunk.split()) <= 150 for chunk in chunks)
    assert chunks[0].split()[0] == "w0"
    assert chunks[-1].split()[-1] == "w999"


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text(TEN_WORDS, size=4, overlap=4)


def test_chunk_pages_keeps_file_and_page():
    pages = [
        {"file": "a.pdf", "page": 1, "text": TEN_WORDS},
        {"file": "b.pdf", "page": 7, "text": "short page"},
    ]
    chunks = chunk_pages(pages, size=4, overlap=2)
    assert len(chunks) == 5
    assert all(c["file"] == "a.pdf" and c["page"] == 1 for c in chunks[:4])
    assert chunks[4] == {"file": "b.pdf", "page": 7, "text": "short page"}