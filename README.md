# rag-doc-qa

Ask questions about a folder of PDFs from the command line, and get answers with page sources you can check.

## At a glance

- **What:** a command-line tool that answers questions about PDFs, with page numbers you can check.
- **Built with:** Python, local embeddings (sentence-transformers), Claude API (Haiku), LlamaIndex, pytest (21 tests).
- **What I did:** built RAG by hand first, then rebuilt it with LlamaIndex as an agent with two tools, and compared all versions on the same 10 test questions, checked and marked by hand.
- **Key finding:** finding the right page was the hardest part. My first version found it for 2 of 8 questions; better chunks raised that to 5/8, and the agent to 7/8. I explain below why these gains need care.
- **Honest numbers:** all results are from my own runs, on a small test set (13 questions).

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

### Simple RAG (built by hand)

```mermaid
flowchart LR
    subgraph ingest["ingest: run once (local, free)"]
        A["PDF"] --> B["Text per page<br/>pypdf"]
        B --> C["Chunks<br/>150 words each"]
        C --> D["Embeddings<br/>384 numbers per chunk"]
        D --> E[("index/<br/>numpy + chunks.json")]
    end
    subgraph ask["ask: every question"]
        Q["Your question"] --> F["Embed the question"]
        F --> G["Top 3 closest chunks"]
        G --> H["Claude Haiku<br/>answers only from the chunks"]
        H --> I["Answer with<br/>[file, p. N] sources"]
    end
    E --> G
```

- `pypdf` reads each page and keeps its page number.
- The text is split into small pieces ("chunks") of 150 words, with 30 words of overlap.
- `all-MiniLM-L6-v2` turns each chunk into 384 numbers that stand for its meaning. It runs locally, for free.
- The question is turned into numbers the same way. The 3 chunks closest in meaning (cosine similarity) are sent to Claude Haiku.
- Claude must answer only from those chunks, cite the pages, and say "I don't know" if the answer isn't there.
- No database: the vectors are a `numpy` file and the chunk data is `chunks.json`, both in `index/`.

### Agent mode (LlamaIndex)

- LlamaIndex splits the same pages into 859 chunks ("nodes"), with the same local embedding model.
- The agent gets two tools: `search_facts` (top 3 chunks, for specific facts) and `summarize` (reads the whole document, for broad questions).
- Claude decides which tool to call, writes its own search words, and can search again if the result is weak (at most 6 steps).

```mermaid
flowchart TD
    Q["Your question"] --> A{"Claude decides<br/>the next step"}
    A -->|"specific fact"| S["search_facts<br/>top 3 chunks"]
    A -->|"broad question"| M["summarize<br/>reads the whole PDF"]
    S --> R["Tool result"]
    M --> R
    R -->|"weak result: search again<br/>in new words"| A
    A -->|"enough information,<br/>or 6 steps reached"| F["Final answer<br/>with [file, p. N] sources"]
```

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

Simple RAG:

```
python main.py ingest       # build the index once (local, free)
python main.py ask "From what date do the rules on prohibited AI practices apply?"
python main.py evaluate     # 10 test questions = 20 Claude calls, saved in results/
python -m pytest            # 21 tests, no API key needed
```

- `ask -k 5` sends 5 chunks instead of 3.
- `ingest --chunks articles` makes one chunk per article of the law instead of word chunks (see Results).
- Any PDFs work: put them in `docs/`, or run `python main.py ingest my_folder`.

Agent mode (it builds its own index each run, so it takes a moment to start):

```
python main.py agent "What is the maximum fine for using a prohibited AI practice, and from what date does the AI Act generally apply?"
python main.py evaluate --mode agent   # LlamaIndex RAG and the agent; the agent makes several Claude calls per question
```

The PDF is the original 2024 text. The AI Act was amended in July 2026 (Regulation (EU) 2026/1744, "Digital Omnibus on AI"), so some dates in the answers may be out of date. The tool answers from the document you give it.

## Results

All numbers are from my own runs: Claude Haiku, top 3 chunks, one run. LLM answers change a little between runs.

**How I measured:** 10 test questions, 8 that the PDF answers and 2 that it can't. I checked every answer and page in the PDF, and marked every answer by hand. A fact counts as correct only if the key number or date matches. An "I don't know" on an answerable question counts as wrong.

- **Correct:** the final answer is right.
- **Hit rate:** search found the right page (it was among the chunks sent to Claude).

```mermaid
flowchart LR
    Q["Test question"] --> S["Search"]
    S -->|"right page found?"| H["Hit rate"]
    S --> C["Claude answers"]
    C -->|"answer right?<br/>(marked by hand)"| K["Correct"]
```

Think of a library: the hit rate checks if the librarian brought the right book; "correct" checks if the student wrote the right answer from it.

### 1. Does retrieval help?

| | Word chunks 150/30 | Article chunks 180/30 |
| --- | --- | --- |
| Correct without retrieval | 7/8 | 7/8 |
| Correct with retrieval | 2/8 | 4/8 |
| Hit rate (right page in the top 3) | 2/8 | 5/8 |
| "I don't know" when it should, without retrieval | 1/2 | 1/2 |
| "I don't know" when it should, with retrieval | 2/2 | 2/2 |

Claude already knows the EU AI Act from its training, so it does well without retrieval. With retrieval it may only use the 3 chunks, so the answer is only as good as the search. Retrieval still gives page sources you can check and an honest "I don't know", and it is the only way for documents Claude has never seen (private or new ones).

### 2. Search experiments

Search only, no Claude calls, the same 8 questions.

| Embedding model | Words 150/30 | Words 300/50 |
| --- | --- | --- |
| all-MiniLM-L6-v2 (reads 256 tokens) | 2/8 | 4/8 |
| bge-small-en-v1.5 (reads 512 tokens) | 3/8 | 2/8 |

All differences are 1 or 2 questions, so there is no clear winner. Looking inside the misses showed two causes: word chunks mix two articles of the law, and users' words differ from the law's words ("AI Act" vs "this Regulation").

### 3. Honest check: 5 new questions

To fix the mixed chunks, I added article chunks: one chunk per article, never mixing two. I chose this idea by studying the 8 questions above, so I tested it on 5 new questions. They were written and checked before any search was run, committed to Git, and run once.

| Chunks | 8 old questions | 5 new questions |
| --- | --- | --- |
| Words 150/30 (default) | 2/8 | 3/5 |
| Words 180/30 | 3/8 | 2/5 |
| Articles 180/30 | 5/8 | 3/5 |

The gain on the old questions did not repeat on the new ones. Article chunks also leave out the recitals and annexes (the long introduction and the appendices of the law), so a question like "Is my kind of AI high-risk?" (Annex III) can never be found. That is why word chunks stay the default.

### 4. Agent mode with LlamaIndex

I added one extra mode to keep the comparison fair: **LlamaIndex RAG without the agent**. It uses the same 859 nodes as the agent, but searches once. So the last two rows differ only in the agent loop. Same 10 questions, top 3 chunks per search. The first three rows are from the runs above.

| Mode | Chunks | Correct | Hit rate | "I don't know" when it should |
| --- | --- | --- | --- | --- |
| Without retrieval | – | 7/8 | – | 1/2 |
| Simple RAG | my word chunks 150/30 | 2/8 | 2/8 | 2/2 |
| Simple RAG | my article chunks 180/30 | 4/8 | 5/8 | 2/2 |
| LlamaIndex RAG (no agent) | 859 LlamaIndex nodes | 3/8 | 3/8 | 2/2 |
| Agent | 859 LlamaIndex nodes | 6/8 | 7/8 | 2/2 |

What the numbers mean:

- The agent's hit rate counts the pages from all its searches (up to 5 per question). The other modes search once. So 7/8 vs 3/8 is not a like-for-like comparison.
- Some agent searches used words Claude knew from its training (for example "EUR 35 000 000 or 7%"). That helps with a famous law, but not with private documents Claude has never seen, so 6/8 may be too high for real use.
- On the 2 broad questions, the agent called `summarize`. The lists were correct, but most items had no page citations.
- More steps also mean more ways to fail. On one question, one search was enough for LlamaIndex RAG, but the agent kept searching, hit its 6-step limit and gave no answer. The agent also costs several Claude calls per question.
- These are the same 8 questions I used for earlier decisions, and each mode ran once.

## What I learned

- Retrieval sets the limit. If search misses the right page, the answer fails, even when Claude does its job well.
- Measure instead of guessing. The chunk size that fits the model's 256-token limit scored worst, and a model that reads more text did not search better.
- Choosing settings on your test questions makes the score look too good. Article chunks went from 2/8 to 5/8 on the questions I used to design them, but tied on new questions.
- An agent can find more by rewriting the search and trying again, but its score needs care: more searches per question, help from the model's own memory, and more ways to fail. For a simple question, simple RAG is cheaper, faster and easier to test.

## What I would improve next

- Test a smarter embedding model, one that knows "AI Act" means "this Regulation", on fresh questions.
- Write many more test questions. 13 questions are too few to show small differences.
- Index the recitals and annexes too when using article chunks, so questions about Annex III can be answered.
- For sensitive documents, swap Claude for a local LLM. The embeddings and search already run locally, but the retrieved chunks are sent to the Claude API.
