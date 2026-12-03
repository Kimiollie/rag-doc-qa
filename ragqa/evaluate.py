"""Evaluate: ask each test question with and without retrieval, and save the results."""
import csv
from datetime import date
from pathlib import Path

from ragqa.index import load_index, search
from ragqa.llm import answer_with_sources, answer_without_sources

RESULTS_DIR = Path("results")


def load_questions(path):
    """Read the test questions from a CSV file. Return a list of dicts."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def chunk_page_list(chunk):
    """All pages of a chunk as a list. Word chunks only have "page"."""
    return chunk.get("pages", [chunk["page"]])


def page_found(found, file, page):
    """Was the expected page among the retrieved chunks?
    Return 1 or 0, or "" when the question has no expected page."""
    if not page:
        return ""
    for chunk in found:
        if chunk["file"] == file and int(page) in chunk_page_list(chunk):
            return 1
    return 0


def evaluate(questions_path, k=3, results_dir=RESULTS_DIR):
    """Run every question without and with retrieval. Save one CSV row per question."""
    questions = load_questions(questions_path)
    embeddings, chunks = load_index()

    # Name the file after the chunk type, and never overwrite old results (hand marks!).
    # This check runs before any Claude call, so a mistake costs no money.
    chunk_type = "articles" if "pages" in chunks[0] else "words"
    out_path = Path(results_dir) / f"eval_{date.today()}_{chunk_type}.csv"
    if out_path.exists():
        raise FileExistsError(f"{out_path} already exists. Move or rename it first.")

    rows = []
    for number, q in enumerate(questions, start=1):
        print(f"[{number}/{len(questions)}] {q['question']}")
        found = search(q["question"], embeddings, chunks, k=k)
        rows.append({
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "expected_page": q["page"],
            "retrieved_pages": " ".join(
                "+".join(str(p) for p in chunk_page_list(chunk)) for chunk in found
            ),
            "page_hit": page_found(found, q["file"], q["page"]),
            "answer_without": answer_without_sources(q["question"]),
            "answer_with": answer_with_sources(q["question"], found),
            "correct_without": "",
            "correct_with": "",
        })

    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    hits = [row["page_hit"] for row in rows if row["page_hit"] != ""]
    print(f"\nChunks: {chunk_type}. Retrieval hit rate: {sum(hits)}/{len(hits)}")
    print(f"Saved {out_path}")
    return rows