"""Tests for page_found in ragqa/evaluate.py. No index and no API needed."""
from ragqa.evaluate import page_found

ARTICLE_CHUNK = {"file": "law.pdf", "page": 51, "pages": [51, 52], "text": "..."}
WORD_CHUNK = {"file": "law.pdf", "page": 115, "text": "..."}


def test_hit_on_second_page_of_chunk():
    assert page_found([ARTICLE_CHUNK], "law.pdf", "52") == 1


def test_miss_when_page_not_in_chunk():
    assert page_found([ARTICLE_CHUNK], "law.pdf", "53") == 0


def test_wrong_file_is_a_miss():
    assert page_found([ARTICLE_CHUNK], "other.pdf", "51") == 0


def test_word_chunks_still_work():
    assert page_found([WORD_CHUNK], "law.pdf", "115") == 1


def test_no_expected_page():
    assert page_found([ARTICLE_CHUNK], "", "") == ""