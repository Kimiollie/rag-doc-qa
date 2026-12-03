"""Call Claude: answer a question with sources, or without sources."""
from anthropic import Anthropic
from dotenv import load_dotenv

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 2000

load_dotenv()
client = Anthropic()

SYSTEM_WITH_SOURCES = (
    "You answer questions using only the sources you are given. "
    "After each fact, cite its source as [file, p. N]. "
    "If the sources do not contain the answer, say \"I don't know\"."
)

SYSTEM_WITHOUT_SOURCES = (
    "You answer questions briefly. If you are not sure, say \"I don't know\"."
)


def call_claude(system, user_message, max_tokens=MAX_TOKENS):
    """Send one message to Claude and return the text of its answer."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user_message}],
    )
    if response.stop_reason == "max_tokens":
        print(f"  WARNING: answer cut off at {max_tokens} tokens")
    return "".join(block.text for block in response.content if block.type == "text")


def format_sources(chunks):
    """Join the chunks into one text, each with a [file, p. N] label."""
    parts = []
    for chunk in chunks:
        pages = chunk.get("pages", [chunk["page"]])  # article chunks can have several pages
        label = ", ".join(str(p) for p in pages)
        parts.append(f"[{chunk['file']}, p. {label}]\n{chunk['text']}")
    return "\n\n".join(parts)


def answer_with_sources(question, chunks):
    """RAG: Claude answers using only the given chunks."""
    message = f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {question}"
    return call_claude(SYSTEM_WITH_SOURCES, message)


def answer_without_sources(question):
    """No RAG: Claude answers from its own knowledge."""
    return call_claude(SYSTEM_WITHOUT_SOURCES, question)


if __name__ == "__main__":
    print(call_claude("You are a friendly assistant.", "Say hello in one short sentence."))

    fake_chunks = [{"file": "test.pdf", "page": 1, "text": "The office cat is called Pixel."}]
    for question in ["What is the office cat called?", "What is the capital of France?"]:
        print(f"\nQ: {question}")
        print("With sources:", answer_with_sources(question, fake_chunks))
        print("Without sources:", answer_without_sources(question))