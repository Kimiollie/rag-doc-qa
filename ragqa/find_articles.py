"""Find the "Article N" headings in the EU AI Act text."""
import re

from ragqa.pdf_loader import load_pdf

# A heading is a whole line with only "Article" and a number, e.g. "Article 113".
ARTICLE_HEADING = re.compile(r"^\s*Article\s+(\d+)\s*$", re.MULTILINE)

# The annexes start with a line "ANNEX I". After it, "Article N" lines are not headings.
ANNEX_START = re.compile(r"^\s*ANNEX\s+I\s*$", re.MULTILINE)


def find_articles(pages):
    """Return a list of {number, title, page}, one for each article heading."""
    articles = []
    for page in pages:
        text = page["text"]

        annex = ANNEX_START.search(text)
        if annex:
            text = text[: annex.start()]  # keep only the text before "ANNEX I"

        for match in ARTICLE_HEADING.finditer(text):
            rest = text[match.end():].strip()
            title = rest.split("\n", 1)[0].strip()  # the next line is the title
            articles.append({
                "number": int(match.group(1)),
                "title": title,
                "page": page["page"],
            })

        if annex:
            break  # everything after this page is annexes
    return articles


if __name__ == "__main__":
    pages = load_pdf("docs/eu-ai-act.pdf")
    articles = find_articles(pages)

    for a in articles:
        print(f"Article {a['number']:>3}  p. {a['page']:>3}  {a['title']}")

    # Checks: we expect Articles 1 to 113, each one exactly once, in order.
    numbers = [a["number"] for a in articles]
    print(f"\nFound {len(articles)} articles")
    print("Missing:", [n for n in range(1, 114) if n not in numbers])
    print("Duplicates:", sorted({n for n in numbers if numbers.count(n) > 1}))
    print("In order:", numbers == sorted(numbers))
