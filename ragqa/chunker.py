"""Split page text into overlapping chunks of words."""
from ragqa.pdf_loader import load_folder


def chunk_text(text, size=150, overlap=30):
    """Split text into chunks of `size` words.
    Each chunk repeats the last `overlap` words of the chunk before it."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    chunks = []
    step = size - overlap
    for start in range(0, len(words), step):
        chunk = words[start:start + size]
        chunks.append(" ".join(chunk))
        if start + size >= len(words):
            break
    return chunks


def chunk_pages(pages, size=150, overlap=30):
    """Chunk every page. Each chunk keeps the file name and page number of its page."""
    chunks = []
    for page in pages:
        for text in chunk_text(page["text"], size, overlap):
            chunks.append({"file": page["file"], "page": page["page"], "text": text})
    return chunks


if __name__ == "__main__":
    demo = "one two three four five six seven eight nine ten"
    for chunk in chunk_text(demo, size=4, overlap=2):
        print(chunk)

    pages = load_folder("docs")
    chunks = chunk_pages(pages)
    print(f"\n{len(pages)} pages -> {len(chunks)} chunks")
    first = chunks[0]
    words = len(first["text"].split())
    print(f"First chunk: {first['file']}, page {first['page']}, {words} words")