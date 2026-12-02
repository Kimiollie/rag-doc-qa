"""Turn chunks into embeddings, save and load them, and search by similarity."""
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from ragqa.chunker import chunk_pages
from ragqa.pdf_loader import load_folder

MODEL_NAME = "all-MiniLM-L6-v2"
INDEX_DIR = Path("index")

_model = None


def get_model():
    """Load the embedding model the first time, then reuse it."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed(texts):
    """Turn a list of texts into a numpy array with one row (vector) per text.
    Every row has length 1, so a dot product is the cosine similarity."""
    return get_model().encode(texts, normalize_embeddings=True)


def build_index(chunks, index_dir=INDEX_DIR):
    """Embed all chunks and save them as embeddings.npy and chunks.json."""
    index_dir = Path(index_dir)
    index_dir.mkdir(exist_ok=True)
    embeddings = embed([chunk["text"] for chunk in chunks])
    np.save(index_dir / "embeddings.npy", embeddings)
    with open(index_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    return embeddings


def load_index(index_dir=INDEX_DIR):
    """Load the saved embeddings and chunks."""
    index_dir = Path(index_dir)
    embeddings = np.load(index_dir / "embeddings.npy")
    with open(index_dir / "chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)
    return embeddings, chunks


def search(question, embeddings, chunks, k=3):
    """Return the k chunks most similar to the question, best first, with their scores."""
    question_vector = embed([question])[0]
    scores = embeddings @ question_vector
    top = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": float(scores[i])} for i in top]


if __name__ == "__main__":
    chunks = chunk_pages(load_folder("docs"))
    print(f"Embedding {len(chunks)} chunks...")
    build_index(chunks)

    embeddings, chunks = load_index()
    print(f"Index shape: {embeddings.shape}")

    question = "What is the maximum fine for using a prohibited AI practice?"
    print(f"\nQuestion: {question}\n")
    for result in search(question, embeddings, chunks):
        print(f"[{result['file']}, p. {result['page']}] score={result['score']:.3f}")
        print(result["text"][:200], "\n")