"""Command line: ingest PDFs, ask questions about them, and evaluate the answers."""
import argparse

from ragqa.article_chunker import chunk_articles
from ragqa.chunker import chunk_pages
from ragqa.evaluate import chunk_page_list, evaluate, evaluate_agent
from ragqa.index import build_index, load_index, search
from ragqa.llm import answer_with_sources
from ragqa.pdf_loader import load_folder


def ingest(folder, chunk_type):
    """Read all PDFs in the folder, chunk them, and save the index."""
    pages = load_folder(folder)
    if chunk_type == "articles":
        chunks = chunk_articles(pages)
    else:
        chunks = chunk_pages(pages)
    build_index(chunks)
    print(f"Indexed {len(pages)} pages as {len(chunks)} {chunk_type} chunks.")


def ask(question, k):
    """Find the k best chunks for the question and let Claude answer from them."""
    embeddings, chunks = load_index()
    found = search(question, embeddings, chunks, k=k)
    print("Retrieved chunks:")
    for chunk in found:
        pages = ", ".join(str(p) for p in chunk_page_list(chunk))
        print(f"  [{chunk['file']}, p. {pages}] score={chunk['score']:.3f}")
    print()
    print(answer_with_sources(question, found))


def main():
    parser = argparse.ArgumentParser(description="Ask questions about a folder of PDFs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Read PDFs and build the index")
    ingest_parser.add_argument("folder", nargs="?", default="docs", help="Folder with PDFs")
    ingest_parser.add_argument("--chunks", choices=["words", "articles"], default="words",
                               help="words: 150-word chunks; articles: one chunk per article")

    ask_parser = subparsers.add_parser("ask", help="Ask a question about the PDFs")
    ask_parser.add_argument("question", help="Your question, in quotes")
    ask_parser.add_argument("-k", type=int, default=3, help="Number of chunks to use")

    eval_parser = subparsers.add_parser("evaluate", help="Run the test questions and save results")
    eval_parser.add_argument("questions", nargs="?", default="eval/questions.csv",
                             help="CSV file with test questions")
    eval_parser.add_argument("-k", type=int, default=3, help="Number of chunks to use")
    eval_parser.add_argument("--mode", choices=["simple", "agent"], default="simple",
                             help="simple: my own RAG; agent: LlamaIndex RAG and the agent")

    agent_parser = subparsers.add_parser("agent", help="Let an agent answer with two tools (LlamaIndex)")
    agent_parser.add_argument("question", help="Your question, in quotes")

    args = parser.parse_args()
    if args.command == "ingest":
        ingest(args.folder, args.chunks)
    elif args.command == "ask":
        ask(args.question, args.k)
    elif args.command == "evaluate":
        if args.mode == "agent":
            evaluate_agent(args.questions)
        else:
            evaluate(args.questions, args.k)
    elif args.command == "agent":
        from ragqa.agent import ask_agent  
        ask_agent(args.question)


if __name__ == "__main__":
    main()