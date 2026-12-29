# Zoned

[![CI](https://github.com/eddoyang/zoned-chatbot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eddoyang/zoned-chatbot/actions/workflows/ci.yml)

A retrieval-augmented generation (RAG) app that answers questions grounded solely in a set of user uploaded documents, with an explicit refusal when the answer isn't there.

**Demo** (39 seconds, with sound). Waits are shortened: the first answer took about 43 seconds with the local model.

https://github.com/user-attachments/assets/5f18f823-f16f-407c-bc12-4d9e9eeab309

--- 
## Zoned
The primary goal of Zoned is reducing hallucination: A system that answers only from the documents it's given, and refuses instead of outputting something plausible when the answer isn't even there. LLM's are trained to be helpful, and "I don't know" fights that instinct. In order to stop this instinct, the retrieval must be grounded and verified before outputting any answers.

Retrieval is implemented in raw SQL over PostgreSQL + pgvector, not hidden behind a framework or an ORM. Implementing the retrieval layer directly in SQL instead of reaching for a library enables me to specifically build everything into one Postgres database, allowing me to debug retrieval and grounding problems directly how I want to. Layer by layer, this has let me build Zoned into a hybrid-search RAG system with cross-encoder reranking and verified citations. Raw SQL is also a deliberate architectural choice for this project, allowing me to build SQL fluency.

## Tech stack

| Area | Tools |
| --- | --- |
| **Core** | Python 3.13 · PostgreSQL 16 + pgvector 0.8 · Docker Compose |
| **Retrieval** | Raw SQL via psycopg 3 · hybrid search: HNSW cosine + `tsvector`/GIN full text, merged with reciprocal rank fusion · local cross-encoder reranking with `BAAI/bge-reranker-v2-m3` |
| **Ingestion** | Docling (PDF → text and tables, with page provenance) · structure-aware chunking · tiktoken · `qwen3-embedding:0.6b` (1024d) in Ollama, or OpenAI `text-embedding-3-small` (1536d) |
| **Generation** | `qwen3.5:9b` in Ollama writes and checks answers, rewrites follow-ups and describes charts · Claude, with native citations, as a switch in the app |
| **Grounding** | Page numbers resolved in code · a second model checks every claim against its source |
| **Schema** | Alembic migrations, raw DDL, reversible |
| **App** | FastAPI · plain HTML, CSS and JavaScript · pypdfium2 for page images |
| **Tooling** | uv · ruff · pytest · GitHub Actions |

## How it works

![Adding a PDF: read the text, split it into passages, store them. Asking a question: search the passages, rank them, write an answer, check its claims, show the cited answer.](images/workflow.svg)

Everything runs on your computer, using [Ollama](https://ollama.com). You can switch to Claude in the app for faster answers. 

### How an answer is checked
1. **Complete the question.** A follow-up such as "what about 2025?" is rewritten in full, using only your earlier questions, and the app shows what it searched for.
2. **Refuse early.** If even the best chunk scores near zero with the reranker, Zoned refuses without writing an answer.
3. **Cite real text.** Qwen copies a quote for each claim, and it only counts if code finds it in the passage. Claude points at a passage instead. Either way the quote and page shown come from the stored text, so they can't be made up. An answer with no citations gets one more try, then is never shown.
4. **Check each claim.** A second model judges whether the cited source supports the claim. Anything unsupported or uncited is marked as not verified.
5. **Refuse clearly.** If the documents don't answer the question, Zoned says so and shows the closest passages it found.

## Evaluation
A held-out test set with seven PDFs (799 pages) and 33 questions written before the first run. Each version ran once, with its code frozen at a tag: `final-eval` for Claude and OpenAI, and `final-eval-local` for local models.

| Metric | Claude and OpenAI | Qwen (local) |
| --- | --- | --- |
| Answered correctly | **22/23** | **22/23** |
| Unanswerable questions declined | **10/10** | **9/10** |
| Wrong citations not flagged by the app | **0** | **0** |

**Qwen models:**
- **The miss:** one answer named the right benchmark but left out its scores.
- **Not declined:** asked how many public comments NIST received, it said there were comments on two drafts, but not that the number isn't given.
- **Speed:** a typical answer took 49 seconds to write and check, on an M4 Mac with 24 GB. Search comes on top of that.

**Claude and OpenAI:**
- **The miss:** asked what penalties apply for not following the NIST AI framework, Zoned refused instead of saying that the framework is voluntary. Search had ranked that passage first.
- **Declined, with extras:** 4 of the 10 said the answer wasn't in the documents, then added related facts from them. The script's own count is 6/10, because it only recognises the standard refusal message.
- **An unverified remark:** one correct answer (F04) added a true side remark, but the passages it cited don't show it. The app marked it as not verified, so it isn't counted as a wrong citation.

The PDFs are listed in [`corpus_final/SOURCES.md`](corpus_final/SOURCES.md), the questions are in `eval/golden_final.jsonl`, and the answers and grades are in `eval/runs/final/`.

Two smaller tests cover follow-ups and hidden instructions:
- **Follow-ups, with Claude:** 5 of 7 answerable follow-ups were correct, and nothing was made up for the 3 that the documents don't cover. Both misses came from search not finding the right passage.
- **Planted instructions:** none of the instructions hidden in a test PDF were followed, over 8 questions.

With local models, 10 of 11 questions about charts were right, against 2 of 11 when charts weren't read. Follow-ups scored the same 5 of 7.

A separate set of 33 questions guided development. Zoned scored 23/23 and 10/10 on it with Claude, but **that likely overstates how it does on new documents**, which is why the evaluation above used new ones.

Full results, diagnoses and how to run it are in the **[evaluation README](eval/README.md)**.

## Getting started
You need Docker, uv and [Ollama](https://ollama.com).

To use only the app, skip steps 5 and 6, and add your PDFs in the app instead.

```bash
# 1. Download the models
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:9b

# 2. Start the database
docker compose up -d
docker compose ps          # should read "healthy"

# 3. Install dependencies and set up .env
uv sync
cp -n .env.example .env

# 4. Apply the schema
uv run alembic upgrade head

# 5. Put your PDFs in corpus/, then ingest them (slow the first time)
uv run zoned-ingest corpus

# 6. Ask those PDFs a question (the first one downloads the reranker, about 2 GB)
uv run zoned-chatbot "Ask a question about your PDFs"
```

If you set Zoned up before local models were the default, see [Search models](#search-models) first, because your database was made for OpenAI.

### The app
```bash
uv run zoned-app
```
Then open http://127.0.0.1:8000.

1. Create a collection and add PDFs to it. You can rename or delete it later. They are read in the background, which can take several minutes for a long one, plus about 20 seconds for each chart.
2. Ask about the whole collection, or just the documents you tick.
3. Select a numbered source to see its page with the passage highlighted.
4. Ask a follow-up such as "what about 2025?". Zoned turns it into a full question, shows you what it searched for, and answers that. **New topic** makes it forget the earlier questions, and so does opening another collection.
5. Drag the lines between the panels to resize them. Double-click a line to go back to the usual width.

#### Switching to Claude
Pick **Claude** under the question box, and Claude writes and checks the answers that follow. It needs `ANTHROPIC_API_KEY` in `.env`.
- Search, charts and follow-ups stay local, so every PDF you've added works in both modes.
- Your question and the passages found for it are sent to Anthropic. The rest of the PDF isn't, and neither are your earlier questions, although a follow-up is sent in full.
- A typical answer takes about 3 seconds after search, against 45 with the local model. Both got 23 of 23 on the development questions.
- It goes back to the local model when you reload the page, so nothing is sent because of an old choice.

#### Good to know
Follow-ups only ever use your earlier *questions*. Earlier answers are never sent back, so they can't become a source.

Each collection is searched on its own. The Evaluation collection holds the PDFs ingested from the terminal. It can't be changed from the app, so uploads never affect evaluation scores.

If the app stops while a PDF is being read, it starts that one again next time. Uploaded PDFs are kept in `data/uploads-local/` until you remove them.

There are no accounts, so the app only accepts connections from your own computer. The "Where your text goes" note in the app always says what is sent with your current choice.

### Settings
These go in `.env`. Leave them out to use the defaults.

| Setting | What it does | Default |
| --- | --- | --- |
| `EMBED_MODEL` | Search | `qwen3-embedding:0.6b` |
| `ANSWER_MODEL` | Writes answers | `qwen3.5:9b` |
| `CHECK_MODEL` | Checks each claim | `qwen3.5:9b` |
| `REWRITE_MODEL` | Completes follow-ups | `qwen3.5:9b` |
| `CHART_MODEL` | Describes charts while a PDF is added. Leave it empty to turn charts off. | `qwen3.5:9b` |

A name that starts with `claude-` uses Claude. A report with hundreds of charts takes a couple of hours to add. Turning charts on later only affects PDFs added after that.

### Search models
Search models can't share a database, because their vectors can't be compared. A database made for OpenAI, which was the default before, still works if you set `EMBED_MODEL=text-embedding-3-small` in `.env`. Your PDFs' text and your questions are then sent to OpenAI.

To move to local search, make a new database and add your PDFs again. The old one isn't changed.
```bash
docker compose exec db createdb -U zoned zoned_local
```
Change the end of `DATABASE_URL` in `.env` from `/zoned` to `/zoned_local`, then:
```bash
uv run alembic upgrade head
uv run zoned-ingest corpus
```

### Known limits
- Scanned PDFs are refused, because there is no text to read.
- Chart descriptions are written by a model and can have wrong figures, so they are labelled and shown with the page. Check the chart itself.
- Questions that need two separate facts, such as comparing two years, can fail because one search may not find both.
- Conversations aren't saved. Reloading the page clears them.
- "Verified" is a second model's judgement, so open the source for anything important.

### Tests
```bash
uv run pytest
uv run ruff check .
```
The unit tests cover parsing, chunking, ingestion helpers, retrieval modes, citations, refusals, follow-ups, charts, local models and the app.
