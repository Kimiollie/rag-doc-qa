"""Phase 4: the RAG rebuilt with LlamaIndex. 4a: a vector index and a summary index."""
import sys

from dotenv import load_dotenv
from llama_index.core import Document, Settings, SummaryIndex, VectorStoreIndex, PromptTemplate
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.anthropic import Anthropic

from ragqa.pdf_loader import load_folder

MODEL = "claude-haiku-5-5"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QA_PROMPT = PromptTemplate(
    "You answer questions using only the sources below. "
    "Each source starts with its file and page. "
    "After each fact, cite its source as [file, p. N]. "
    "If the sources do not contain the answer, say \"I don't know\".\n\n"
    "Sources:\n{context_str}\n\n"
    "Question: {query_str}\n"
    "Answer: "
)

load_dotenv()


def setup_models():
    """Tell LlamaIndex which LLM and which embedding model to use everywhere."""
    Settings.llm = Anthropic(model=MODEL, max_tokens=2000)
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)


def load_documents(folder="docs"):
    """Read the PDFs with my own loader. One LlamaIndex Document per page."""
    pages = load_folder(folder)
    return [
        Document(text=page["text"], metadata={"file": page["file"], "page": page["page"]})
        for page in pages
    ]


def build_indexes(folder="docs"):
    """Split the pages into nodes and build both indexes from the same nodes."""
    documents = load_documents(folder)
    splitter = SentenceSplitter(chunk_size=200, chunk_overlap=30)
    nodes = splitter.get_nodes_from_documents(documents)
    vector_index = VectorStoreIndex(nodes)   # embeds every node (free, local, slow)
    summary_index = SummaryIndex(nodes)      # embeds nothing, just keeps the list
    return vector_index, summary_index, len(nodes)


def print_sources(response):
    """Show which nodes the answer was built from."""
    print("\nSources used:")
    for source in response.source_nodes[:10]:
        meta = source.node.metadata
        score = f"{source.score:.3f}" if source.score is not None else "-"
        print(f"  [{meta['file']}, p. {meta['page']}] score={score}")
    if len(response.source_nodes) > 10:
        print(f"  ... and {len(response.source_nodes) - 10} more")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("vector", "summary"):
        print('Usage: python -m ragqa.agent vector|summary "your question"')
        sys.exit(1)
    mode, question = sys.argv[1], sys.argv[2]

    setup_models()
    vector_index, summary_index, node_count = build_indexes()
    print(f"Built both indexes from {node_count} nodes.")

    if mode == "vector":
        engine = vector_index.as_query_engine(similarity_top_k=3, text_qa_template=QA_PROMPT)
    else:
        engine = summary_index.as_query_engine(response_mode="tree_summarize")

    response = engine.query(question)
    print(f"\nQ: {question}\n\n{response}")
    print_sources(response)