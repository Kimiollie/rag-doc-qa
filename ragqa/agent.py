"""Phase 4: the RAG rebuilt with LlamaIndex. 4a: two indexes. 4b: a router that picks one."""
import sys

import asyncio

from llama_index.core.agent.workflow import FunctionAgent, ToolCallResult
from llama_index.core.tools import FunctionTool
from dotenv import load_dotenv
from llama_index.core import Document, Settings, SummaryIndex, VectorStoreIndex, PromptTemplate
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import RouterQueryEngine
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import QueryEngineTool, ToolMetadata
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

# 4b: the router sees only these names and descriptions, never the documents.
TOOLS = [
    ToolMetadata(
        name="vector_tool",
        description=(
            "Useful for questions about specific facts in the documents, "
            "such as a number, a date, a fine or a definition."
        ),
    ),
    ToolMetadata(
        name="summary_tool",
        description=(
            "Useful for broad questions that need the whole document, "
            "such as an overview or a summary."
        ),
    ),
]
MODES = ("vector", "summary", "router", "choose")

# 4c: the agent's rules. Without a system prompt, the agent has no citation rule.
AGENT_PROMPT = (
    "You answer questions about the documents using only your tools. "
    "Cite every fact as [file, p. N], copied from the tool results. "
    "If the tools do not give the answer, say \"I don't know\"."
)
MAX_STEPS = 6   # safety stop: the agent may loop at most 6 times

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


def build_engines(vector_index, summary_index):
    """4b: the two query engines from 4a, now made in one place."""
    vector_engine = vector_index.as_query_engine(similarity_top_k=3, text_qa_template=QA_PROMPT)
    summary_engine = summary_index.as_query_engine(response_mode="tree_summarize")
    return vector_engine, summary_engine


def build_router(vector_engine, summary_engine):
    """4b: wrap each engine as a tool (engine + name + description) and let Claude pick."""
    tools = [
        QueryEngineTool(query_engine=vector_engine, metadata=TOOLS[0]),
        QueryEngineTool(query_engine=summary_engine, metadata=TOOLS[1]),
    ]
    return RouterQueryEngine(selector=LLMSingleSelector.from_defaults(), query_engine_tools=tools)


def print_choice(result):
    """4b: show which tool was picked and Claude's reason."""
    print(f"\nRouter chose: {TOOLS[result.ind].name}")
    print(f"Reason: {result.reason}")


def choose_only(question):
    """4b: only ask which tool Claude would pick. One small call, no index, no answer."""
    selector = LLMSingleSelector.from_defaults()
    result = selector.select(TOOLS, question)
    print(f"Q: {question}")
    print_choice(result)

def make_tools(vector_engine, summary_engine, found_nodes=None):
    """4c: the two engines as plain Python functions. Name = function name, description = docstring.
    4d: if found_nodes is a list, search_facts adds every node it finds to it."""

    def search_facts(query: str) -> str:
        """Find one specific fact in the documents, such as a number, a date, a fine or a definition."""
        response = vector_engine.query(query)
        if found_nodes is not None:
            found_nodes.extend(response.source_nodes)
        return str(response)

    def summarize(query: str) -> str:
        """Answer a broad question that needs the whole document, such as an overview. Slow and expensive: it reads every page."""
        return str(summary_engine.query(query))

    return [FunctionTool.from_defaults(fn=search_facts), FunctionTool.from_defaults(fn=summarize)]


def build_agent(vector_engine, summary_engine, found_nodes=None):
    """4d: the 4c agent, made in one place so ask_agent and evaluate share it."""
    return FunctionAgent(
        tools=make_tools(vector_engine, summary_engine, found_nodes),
        llm=Settings.llm,
        system_prompt=AGENT_PROMPT,
    )


async def run_agent(agent, question):
    """4c: run the agent loop and print every tool call while it works.
    4d: also return the tool calls as a list, for the evaluation file."""
    calls = []
    handler = agent.run(user_msg=question, max_iterations=MAX_STEPS)
    async for event in handler.stream_events():
        if isinstance(event, ToolCallResult):
            print(f"\nTool call: {event.tool_name}({event.tool_kwargs})")
            print(f"Result: {event.tool_output}")
            calls.append(f"{event.tool_name}: {event.tool_kwargs.get('query', '')}")
    return await handler, calls


def ask_agent(question):
    """4c: build the indexes and tools, then let the agent answer."""
    setup_models()
    vector_index, summary_index, node_count = build_indexes()
    print(f"Built both indexes from {node_count} nodes.")
    vector_engine, summary_engine = build_engines(vector_index, summary_index)
    agent = build_agent(vector_engine, summary_engine)
    response, _ = asyncio.run(run_agent(agent, question))
    print(f"\nQ: {question}\n\nAgent answer:\n{response}")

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
    if len(sys.argv) != 3 or sys.argv[1] not in MODES:
        print('Usage: python -m ragqa.agent vector|summary|router|choose "your question"')
        sys.exit(1)
    mode, question = sys.argv[1], sys.argv[2]

    setup_models()

    if mode == "choose":
        choose_only(question)
        sys.exit(0)

    vector_index, summary_index, node_count = build_indexes()
    print(f"Built both indexes from {node_count} nodes.")
    vector_engine, summary_engine = build_engines(vector_index, summary_index)

    if mode == "vector":
        engine = vector_engine
    elif mode == "summary":
        engine = summary_engine
    else:
        engine = build_router(vector_engine, summary_engine)

    response = engine.query(question)
    print(f"\nQ: {question}")
    if mode == "router":
        print_choice(response.metadata["selector_result"])
    print(f"\n{response}")
    print_sources(response)