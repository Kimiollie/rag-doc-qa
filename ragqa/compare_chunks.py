"""Compare the retrieval hit rate for different chunk sizes. Search only, no Claude calls."""
from ragqa.chunker import chunk_pages
from ragqa.evaluate import load_questions, page_found
from ragqa.index import embed, search
from ragqa.pdf_loader import load_folder

SETTINGS = [(300, 50), (180, 30), (150, 30)]


def hit_results(questions, chunks, k=3):
    """Embed the chunks in memory. For each question, return 1, 0 or "" (no expected page)."""
    embeddings = embed([chunk["text"] for chunk in chunks])
    results = []
    for q in questions:
        found = search(q["question"], embeddings, chunks, k=k)
        results.append(page_found(found, q["file"], q["page"]))
    return results


def main():
    questions = load_questions("eval/questions.csv")
    pages = load_folder("docs")
    for size, overlap in SETTINGS:
        chunks = chunk_pages(pages, size=size, overlap=overlap)
        results = hit_results(questions, chunks)
        hits = [r for r in results if r != ""]
        per_question = " ".join("-" if r == "" else str(r) for r in results)
        print(f"size={size} overlap={overlap}: {len(chunks)} chunks, "
              f"hit rate {sum(hits)}/{len(hits)}  per question: {per_question}")


if __name__ == "__main__":
    main()