"""Look inside search for one test question: the top k chunks, and where the expected page ranks.

Run:  python -m ragqa.inspect_question 4
      python -m ragqa.inspect_question 4 --chunks articles
"""
import argparse

import numpy as np

from ragqa.article_chunker import chunk_articles
from ragqa.chunker import chunk_pages
from ragqa.evaluate import chunk_page_list, load_questions
from ragqa.index import embed
from ragqa.pdf_loader import load_folder


def make_chunks(chunk_type, size, overlap):
    """Build word chunks or article chunks in memory (index/ is not touched)."""
    pages = load_folder("docs")
    if chunk_type == "articles":
        return chunk_articles(pages, size=size, overlap=overlap)
    return chunk_pages(pages, size=size, overlap=overlap)


def inspect_question(number, chunk_type="words", size=150, overlap=30, k=3):
    """Print the top k chunks for test question `number`, then the best chunk from the expected page."""
    q = load_questions("eval/questions.csv")[number - 1]
    chunks = make_chunks(chunk_type, size, overlap)
    embeddings = embed([chunk["text"] for chunk in chunks])
    scores = embeddings @ embed([q["question"]])[0]
    order = np.argsort(scores)[::-1]

    print(f"Q{number}: {q['question']}")
    print(f"Expected: p. {q['page']}   ({chunk_type}, size={size}, overlap={overlap})\n")
    print(f"Top {k}:")
    for rank, i in enumerate(order[:k], start=1):
        pages = ", ".join(str(p) for p in chunk_page_list(chunks[i]))
        print(f"  #{rank} p. {pages} score={scores[i]:.3f}  {chunks[i]['text'][:120]!r}")

    if q["page"]:
        expected = int(q["page"])
        for rank, i in enumerate(order, start=1):
            if expected in chunk_page_list(chunks[i]):
                print(f"\nBest chunk from p. {expected}: rank #{rank} of {len(chunks)}, score={scores[i]:.3f}")
                print(chunks[i]["text"])
                break


def main():
    parser = argparse.ArgumentParser(description="Look inside search for one test question.")
    parser.add_argument("number", type=int, help="question number in eval/questions.csv (1-10)")
    parser.add_argument("--chunks", choices=["words", "articles"], default="words")
    parser.add_argument("--size", type=int, default=None, help="default: 150 for words, 180 for articles")
    parser.add_argument("--overlap", type=int, default=30)
    args = parser.parse_args()

    size = args.size or (180 if args.chunks == "articles" else 150)
    inspect_question(args.number, args.chunks, size, args.overlap)


if __name__ == "__main__":
    main()