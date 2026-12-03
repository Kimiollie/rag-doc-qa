# rag-doc-qa

Ask questions about a folder of PDFs from the command line, and get answers with page sources.

I built this to learn how retrieval-augmented generation (RAG) works, one step at a time, and to measure honestly how well it works. The example document is the EU AI Act (144 pages).

## What it does

```
python main.py ask "What is the fine for giving incorrect or misleading information to national competent authorities?"
```

Answer (real output from my evaluation run, Claude Haiku):

> For supplying incorrect, incomplete, or misleading information to notified bodies or national competent authorities in reply to a request, the fine is up to EUR 7,500,000 or, if the offender is an undertaking, up to 1% of its total worldwide annual turnover for the preceding financial year, whichever is higher [eu-ai-act.pdf, p. 116].
>
> For SMEs, including start-ups, the fine is capped at whichever of those amounts is lower [eu-ai-act.pdf, p. 116].

## How it works

**PDF → text per page → chunks → embeddings → top 3 chunks → Claude answers with [file, p. N] sources**

- `pypdf` reads each page and keeps its page number.
- Text is split into 150-word chunks with 30 words of overlap.
- `all-MiniLM-L6-v2` turns each chunk into 384 numbers. It runs locally, for free.
- The question is embedded the same way. The 3 chunks with the highest cosine similarity are sent to Claude Haiku.
- Claude must answer only from those chunks, cite the pages, and say "I don't know" if the answer isn't there.
- No database: the vectors are a `numpy` file and the chunk data is `chunks.json`, both in `index/`.

## How to run it

You need Python 3 and your own Anthropic API key.

```
git clone https://github.com/Kimiollie/rag-doc-qa.git
cd rag-doc-qa
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your own key in .env
```

Download the official EU AI Act PDF (144 pages, so the page numbers match the test questions):

```
mkdir docs
curl -L -o docs/eu-ai-act.pdf "https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=OJ:L_202401689"
```

Then:

```
python main.py ingest       # build the index once (local, free)
python main.py ask "From what date do the rules on prohibited AI practices apply?"
python main.py evaluate     # 10 test questions = 20 Claude calls, saved in results/
python -m pytest            # 21 tests, no API key needed
```

- `ask -k 5` sends 5 chunks instead of 3.
- `ingest --chunks articles` makes one chunk per article of the law instead of word chunks (see Results).
- Any PDFs work: put them in `docs/`, or run `python main.py ingest my_folder`.

The PDF is the original 2024 text. The AI Act was amended in July 2026 (Regulation (EU) 2026/1744, "Digital Omnibus on AI"), so some dates in the answers may be out of date. The tool answers from the document you give it.

## Results

All numbers are from my own runs: Claude Haiku, top 3 chunks, one run. LLM answers change a little between runs.

### Does retrieval help?

10 test questions: 8 that the PDF answers and 2 that it can't. I checked every answer and page in the PDF, and marked every answer by hand. A fact counts as correct only if the key number or date matches. An "I don't know" on an answerable question counts as wrong.

| | Word chunks 150/30 | Article chunks 180/30 |
| --- | --- | --- |
| Correct without retrieval | 7/8 | 7/8 |
| Correct with retrieval | 2/8 | 4/8 |
| Retrieval hit rate (right page in the top 3) | 2/8 | 5/8 |
| "I don't know" when it should, without retrieval | 1/2 | 1/2 |
| "I don't know" when it should, with retrieval | 2/2 | 2/2 |

Claude already knows the EU AI Act from its training, so it does well without retrieval. With retrieval it may only use the 3 chunks, so the answer is only as good as the search. Retrieval still gives page sources you can check and an honest "I don't know", and it is the only way for documents Claude has never seen (private or new ones).

### Search experiments

Search only, no Claude calls, the same 8 questions. Hit rate = the expected page is in the top 3.

| Embedding model | Words 150/30 | Words 300/50 |
| --- | --- | --- |
| all-MiniLM-L6-v2 (reads 256 tokens) | 2/8 | 4/8 |
| bge-small-en-v1.5 (reads 512 tokens) | 3/8 | 2/8 |

All differences are 1 or 2 questions, so there is no clear winner. Looking inside the misses showed two causes: word chunks mix two articles of the law, and users' words differ from the law's words ("AI Act" vs "this Regulation").

### Honest check: 5 new questions

To fix the mixed chunks, I added article chunks: one chunk per article, never mixing two. I chose this idea by studying the 8 questions above, so I tested it on 5 new questions. They were written and checked before any search was run, committed to Git, and run once.

| Chunks | 8 old questions | 5 new questions |
| --- | --- | --- |
| Words 150/30 (default) | 2/8 | 3/5 |
| Words 180/30 | 3/8 | 2/5 |
| Articles 180/30 | 5/8 | 3/5 |

The gain on the old questions did not repeat on the new ones. Article chunks also leave out the recitals and annexes, so a question like "Is my kind of AI high-risk?" (Annex III) can never be found. That is why word chunks stay the default.

## What I learned

- Retrieval sets the limit. If search misses the right page, the answer fails, even when Claude does its job well.
- Measure instead of guessing. The chunk size that fits the model's 256-token limit scored worst, and a model that reads more text did not search better.
- Choosing settings on your test questions makes the score look too good. Article chunks went from 2/8 to 5/8 on the questions I used to design them, but tied on new questions.

## What I would improve next

- Test a smarter embedding model, one that knows "AI Act" means "this Regulation", on fresh questions.
- Write many more test questions. 13 questions are too few to show small differences.
- Index the recitals and annexes too when using article chunks, so questions about Annex III can be answered.
