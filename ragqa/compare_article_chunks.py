"""Compare the retrieval hit rate: word chunks vs article chunks. Search only, no Claude calls.

Run:  python -m ragqa.compare_article_chunks
      python -m ragqa.compare_article_chunks eval/new_questions.csv
"""
import argparse

from ragqa.article_chunker import chunk_articles
from ragqa.chunker import chunk_pages
from ragqa.compare_chunks import hit_results
from ragqa.evaluate import load_questions
from ragqa.pdf_loader import load_folder


def main():
    parser = argparse.ArgumentParser(description="Hit rate: word chunks vs article chunks.")
    parser.add_argument("questions", nargs="?", default="eval/questions.csv",
                        help="CSV file with test questions (default: eval/questions.csv)")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    print(f"Questions: {args.questions} ({len(questions)} questions)")

    pages = load_folder("docs")
    settings = [
        ("words 150/30 (current)", chunk_pages(pages, size=150, overlap=30)),
        ("words 180/30", chunk_pages(pages, size=180, overlap=30)),
        ("articles 180/30", chunk_articles(pages, size=180, overlap=30)),
    ]
    for name, chunks in settings:
        results = hit_results(questions, chunks)
        hits = [r for r in results if r != ""]
        per_question = " ".join("-" if r == "" else str(r) for r in results)
        print(f"{name:<24} {len(chunks):>4} chunks  hit rate {sum(hits)}/{len(hits)}  "
              f"per question: {per_question}")


if __name__ == "__main__":
    main()