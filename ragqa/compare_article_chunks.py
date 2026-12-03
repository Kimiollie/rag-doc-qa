"""Compare the retrieval hit rate: word chunks vs article chunks. Search only, no Claude calls."""
from ragqa.article_chunker import chunk_articles
from ragqa.chunker import chunk_pages
from ragqa.compare_chunks import hit_results
from ragqa.evaluate import load_questions
from ragqa.pdf_loader import load_folder


def main():
    questions = load_questions("eval/questions.csv")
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