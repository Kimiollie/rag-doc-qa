"""Compare the retrieval hit rate of embedding models and chunk sizes. Search only, no Claude calls."""
import numpy as np
from sentence_transformers import SentenceTransformer

from ragqa.chunker import chunk_pages
from ragqa.evaluate import load_questions, page_found
from ragqa.pdf_loader import load_folder

MODELS = ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
SETTINGS = [(150, 30), (300, 50)]
K = 3


def hit_results(model, questions, chunks, k=K):
    """Embed chunks and questions with one model. For each question return 1, 0 or ""."""
    chunk_vectors = model.encode([chunk["text"] for chunk in chunks], normalize_embeddings=True)
    question_vectors = model.encode([q["question"] for q in questions], normalize_embeddings=True)
    results = []
    for q, question_vector in zip(questions, question_vectors):
        scores = chunk_vectors @ question_vector
        top = np.argsort(scores)[::-1][:k]
        found = [chunks[i] for i in top]
        results.append(page_found(found, q["file"], q["page"]))
    return results


def main():
    questions = load_questions("eval/questions.csv")
    pages = load_folder("docs")
    chunks_by_setting = {
        (size, overlap): chunk_pages(pages, size=size, overlap=overlap)
        for size, overlap in SETTINGS
    }
    for model_name in MODELS:
        model = SentenceTransformer(model_name)
        print(f"{model_name} (reads up to {model.max_seq_length} tokens)")
        for (size, overlap), chunks in chunks_by_setting.items():
            results = hit_results(model, questions, chunks)
            hits = [r for r in results if r != ""]
            per_question = " ".join("-" if r == "" else str(r) for r in results)
            print(f"  size={size} overlap={overlap}: hit rate {sum(hits)}/{len(hits)}  per question: {per_question}")


if __name__ == "__main__":
    main()