"""Evaluate: ask each test question with and without retrieval, and save the results."""
import csv
import asyncio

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

AGENT_FIELDS = [
    "question", "expected_answer", "expected_page",
    "vector_pages", "vector_hit", "answer_vector",
    "agent_tool_calls", "agent_pages", "agent_hit", "answer_agent",
    "correct_vector", "correct_agent",
]


def node_chunks(source_nodes):
    """4d: LlamaIndex nodes as my own chunk dicts, so page_found works on them."""
    return [
        {"file": n.node.metadata["file"], "page": n.node.metadata["page"]}
        for n in source_nodes
    ]


def evaluate_agent(questions_path, results_dir=RESULTS_DIR):
    """4d: run every question with LlamaIndex RAG (no agent) and with the agent.
    Both use the same nodes, so the only difference is the agent loop."""
    out_path = Path(results_dir) / f"eval_{date.today()}_agent.csv"
    if out_path.exists():
        raise FileExistsError(f"{out_path} already exists. Move or rename it first.")

    # Import here, so the normal evaluate doesn't load LlamaIndex (slow).
    from ragqa.agent import build_agent, build_engines, build_indexes, setup_models

    questions = load_questions(questions_path)
    setup_models()
    vector_index, summary_index, node_count = build_indexes()
    print(f"Built both indexes from {node_count} nodes.")
    vector_engine, summary_engine = build_engines(vector_index, summary_index)
    found_nodes = []   # search_facts adds every node it brings to this list
    agent = build_agent(vector_engine, summary_engine, found_nodes)

    asyncio.run(run_agent_eval(questions, vector_engine, agent, found_nodes, out_path))


async def run_agent_eval(questions, vector_engine, agent, found_nodes, out_path):
    """4d: the question loop. Each row is saved as soon as it is done."""
    from ragqa.agent import run_agent

    vector_hits, agent_hits = [], []
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=AGENT_FIELDS)
        writer.writeheader()
        for number, q in enumerate(questions, start=1):
            print(f"\n[{number}/{len(questions)}] {q['question']}")

            # 1. LlamaIndex RAG, no agent: one search, one Claude call.
            response = vector_engine.query(q["question"])
            vector_found = node_chunks(response.source_nodes)

            # 2. The agent: same nodes, but it plans its own searches.
            found_nodes.clear()
            try:
                agent_response, calls = await run_agent(agent, q["question"])
                answer_agent = str(agent_response)
            except Exception as error:   # e.g. more than MAX_STEPS steps
                answer_agent, calls = f"ERROR: {error}", []
            agent_found = node_chunks(found_nodes)

            row = {
                "question": q["question"],
                "expected_answer": q["expected_answer"],
                "expected_page": q["page"],
                "vector_pages": " ".join(str(c["page"]) for c in vector_found),
                "vector_hit": page_found(vector_found, q["file"], q["page"]),
                "answer_vector": str(response),
                "agent_tool_calls": " | ".join(calls),
                "agent_pages": " ".join(str(p) for p in sorted({c["page"] for c in agent_found})),
                "agent_hit": page_found(agent_found, q["file"], q["page"]),
                "answer_agent": answer_agent,
                "correct_vector": "",
                "correct_agent": "",
            }
            writer.writerow(row)
            f.flush()   # write this row to disk now, so a crash later loses nothing we paid for
            if row["vector_hit"] != "":
                vector_hits.append(row["vector_hit"])
                agent_hits.append(row["agent_hit"])

    print(f"\nLlamaIndex RAG hit rate: {sum(vector_hits)}/{len(vector_hits)}")
    print(f"Agent hit rate (search_facts only): {sum(agent_hits)}/{len(agent_hits)}")
    print(f"Saved {out_path}")