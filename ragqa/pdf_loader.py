"""Read PDFs page by page, keeping the file name and page number."""
from pathlib import Path

from pypdf import PdfReader


def load_pdf(path):
    """Read one PDF. Return a list of pages: {file, page, text}."""
    path = Path(path)
    reader = PdfReader(path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({"file": path.name, "page": number, "text": text})
    return pages


def load_folder(folder):
    """Read every PDF in a folder. Return all pages from all files."""
    pages = []
    for path in sorted(Path(folder).glob("*.pdf")):
        pages.extend(load_pdf(path))
    return pages


if __name__ == "__main__":
    pages = load_folder("docs")
    print(f"Loaded {len(pages)} pages")
    if pages:
        first = pages[0]
        print(f"--- {first['file']}, page {first['page']} ---")
        print(first["text"][:1000])