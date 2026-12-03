"""Tests for ragqa/article_chunker.py. Fake pages, so no PDF and no API needed."""
from ragqa.article_chunker import chunk_articles, split_article

# Three fake pages that look like the AI Act:
# recital text, then Article 1 (crosses from page 1 to page 2), Article 2,
# then the annexes, where "Article 2" is only a reference.
FAKE_PAGES = [
    {"file": "law.pdf", "page": 1,
     "text": "Some recital text.\nArticle 1\nSubject matter\nThis Regulation lays down"},
    {"file": "law.pdf", "page": 2,
     "text": "rules for AI.\nArticle 2\nScope\nIt applies to providers.\nANNEX I\nArticle 2\nonly a reference"},
    {"file": "law.pdf", "page": 3,
     "text": "Article 3\nannex text"},
]


def test_one_chunk_per_article():
    chunks = chunk_articles(FAKE_PAGES)
    assert [c["article"] for c in chunks] == [1, 2]


def test_articles_never_mixed():
    first, second = chunk_articles(FAKE_PAGES)
    assert first["text"].startswith("Article 1")
    assert "Article 2" not in first["text"]
    assert second["text"].startswith("Article 2")


def test_recitals_and_annexes_skipped():
    all_text = " ".join(c["text"] for c in chunk_articles(FAKE_PAGES))
    assert "recital" not in all_text
    assert "reference" not in all_text
    assert "annex text" not in all_text


def test_chunk_crossing_pages_keeps_all_pages():
    first = chunk_articles(FAKE_PAGES)[0]
    assert first["pages"] == [1, 2]
    assert first["page"] == 1  # first page, for llm.py


def test_long_article_split_inside_article():
    words = [(f"w{i}", 1) for i in range(25)]
    pieces = split_article(words, size=10, overlap=2)
    assert all(len(piece) <= 10 for piece in pieces)
    assert pieces[0][0][0] == "w0"
    assert pieces[-1][-1][0] == "w24"
    for before, after in zip(pieces, pieces[1:]):
        assert before[-2:] == after[:2]