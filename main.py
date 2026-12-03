"""Command line: ingest PDFs, ask questions about them, and evaluate the answers."""
import argparse

from ragqa.chunker import chunk_pages
from ragqa.evaluate import evaluate
from ragqa.index import build_index, load_index, search
from ragqa.llm import answer_with_sources
from ragqa.pdf_loader import load_folder


def ingest(folder):
    """Read all PDFs in the folder, chunk them, and save the index."""
    pages = load_folder(folder)
    chunks = chunk_pages(pages)
    build_index(chunks)
    print(f"Indexed {len(pages)} pages as {len(chunks)} chunks.")


def ask(question, k):
    """Find the k best chunks for the question and let Claude answer from them."""
    embeddings, chunks = load_index()
    found = search(question, embeddings, chunks, k=k)
    print("Retrieved chunks:")
    for chunk in found:
        print(f"  [{chunk['file']}, p. {chunk['page']}] score={chunk['score']:.3f}")
    print()
    print(answer_with_sources(question, found))


def main():
    parser = argparse.ArgumentParser(description="Ask questions about a folder of PDFs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Read PDFs and build the index")
    ingest_parser.add_argument("folder", nargs="?", default="docs", help="Folder with PDFs")

    ask_parser = subparsers.add_parser("ask", help="Ask a question about the PDFs")
    ask_parser.add_argument("question", help="Your question, in quotes")
    ask_parser.add_argument("-k", type=int, default=3, help="Number of chunks to use")

    eval_parser = subparsers.add_parser("evaluate", help="Run the test questions and save results")
    eval_parser.add_argument("questions", nargs="?", default="eval/questions.csv",
                             help="CSV file with test questions")
    eval_parser.add_argument("-k", type=int, default=3, help="Number of chunks to use")

    args = parser.parse_args()
    if args.command == "ingest":
        ingest(args.folder)
    elif args.command == "ask":
        ask(args.question, args.k)
    elif args.command == "evaluate":
        evaluate(args.questions, args.k)


if __name__ == "__main__":
    main()