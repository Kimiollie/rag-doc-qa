"""Make one chunk per article. Long articles are split inside the article."""
import re

from ragqa.find_articles import ANNEX_START
from ragqa.pdf_loader import load_pdf

# The same heading rule as in find_articles, but for one line at a time.
HEADING_LINE = re.compile(r"^\s*Article\s+(\d+)\s*$")


def article_words(pages):
    """Return one dict per article: {file, number, words}.
    `words` is a list of (word, page) pairs, so every word remembers its page."""
    articles = []
    current = None  # the article we are filling now
    for page in pages:
        text = page["text"]
        annex = ANNEX_START.search(text)
        if annex:
            text = text[: annex.start()]  # keep only the text before "ANNEX I"

        for line in text.split("\n"):
            heading = HEADING_LINE.match(line)
            if heading:  # a new article starts here
                current = {"file": page["file"], "number": int(heading.group(1)), "words": []}
                articles.append(current)
            if current is not None:  # skip all text before Article 1
                for word in line.split():
                    current["words"].append((word, page["page"]))

        if annex:
            break  # everything after this page is annexes
    return articles


def split_article(words, size=180, overlap=30):
    """Split one article's (word, page) list into pieces of at most `size` words.
    Same idea as chunk_text, but every word keeps its page."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    pieces = []
    step = size - overlap
    for start in range(0, len(words), step):
        pieces.append(words[start:start + size])
        if start + size >= len(words):
            break
    return pieces


def chunk_articles(pages, size=180, overlap=30):
    """One chunk per article, or several if the article is long.
    A chunk never mixes two articles. Each chunk keeps a list of its pages."""
    chunks = []
    for article in article_words(pages):
        for piece in split_article(article["words"], size, overlap):
            page_list = sorted({page for _, page in piece})
            chunks.append({
                "file": article["file"],
                "article": article["number"],
                "pages": page_list,
                "page": page_list[0],  # first page, so ask and llm.py still work
                "text": " ".join(word for word, _ in piece),
            })
    return chunks


if __name__ == "__main__":
    pages = load_pdf("docs/eu-ai-act.pdf")
    chunks = chunk_articles(pages)

    articles = {c["article"] for c in chunks}
    lengths = [len(c["text"].split()) for c in chunks]
    print(f"{len(chunks)} chunks from {len(articles)} articles")
    print(f"Longest chunk: {max(lengths)} words, shortest: {min(lengths)} words")
    print(f"Chunks that cross pages: {sum(len(c['pages']) > 1 for c in chunks)}")

    print("\n--- Article 113 ---")
    for c in chunks:
        if c["article"] == 113:
            print(f"pages {c['pages']}, {len(c['text'].split())} words")
            print(c["text"][:300], "...")