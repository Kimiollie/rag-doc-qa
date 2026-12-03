"""Look inside search for one test question: the top k chunks, and where the expected page ranks."""
import sys

import numpy as np

from ragqa.chunker import chunk_pages
from ragqa.evaluate import load_questions
from ragqa.index import embed
from ragqa.pdf_loader import load_folder


def inspect_question(number, size=150, overlap=30, k=3):
    """Print the top k chunks for test question `number`, then the best chunk from the expected page."""
    q = load_questions("eval/questions.csv")[number - 1]
    chunks = chunk_pages(load_folder("docs"), size=size, overlap=overlap)
    embeddings = embed([chunk["text"] for chunk in chunks])
    scores = embeddings @ embed([q["question"]])[0]
    order = np.argsort(scores)[::-1]

    print(f"Q{number}: {q['question']}")
    print(f"Expected: p. {q['page']}   (size={size}, overlap={overlap})\n")
    print(f"Top {k}:")
    for rank, i in enumerate(order[:k], start=1):
        print(f"  #{rank} p. {chunks[i]['page']} score={scores[i]:.3f}  {chunks[i]['text'][:120]!r}")

    if q["page"]:
        for rank, i in enumerate(order, start=1):
            if chunks[i]["page"] == int(q["page"]):
                print(f"\nBest chunk from p. {q['page']}: rank #{rank} of {len(chunks)}, score={scores[i]:.3f}")
                print(chunks[i]["text"])
                break


if __name__ == "__main__":
    number = int(sys.argv[1])
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    overlap = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    inspect_question(number, size, overlap)