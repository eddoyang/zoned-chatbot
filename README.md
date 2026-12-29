# Zoned

[![CI](https://github.com/eddoyang/zoned-chatbot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eddoyang/zoned-chatbot/actions/workflows/ci.yml)

A Retrieval-augmented generation (RAG) that answers questions grounded solely in a set of user uploaded documents, with an explicit refusal when the answer isn't there.

--- 
## Vision
The primary goal of Zoned is reducing hallucination: A system that answers only from the documents it's given, and says "not in the documents" instead of outputting something plausible when the answer isn't even there. Handing an LLM a question and letting it answer from memory allows it to confidently make things up; LLM's are trained to be helpful, and "I don't know" fights that instinct. In order to stop this instinct, the retrieval must be grounded and verified before outputting any answers.

Retrieval is implemented in raw SQL over PostgreSQL + pgvector, not hidden behind a framework or an ORM. Implementing the retrieval layer directly in SQL instead of reaching for a library enables me to specifically build everything into one Postgres database, allowing me to debug retrieval and grounding problems directly how I want to. Layer by layer, this has let me build Zoned into a hybrid-search RAG system with cross-encoder reranking and verified citations. Raw SQL is also a deliberate architectural choice for this project, allowing me to build SQL fluency.

## Tech stack

| Area | Tools |
| --- | --- |
| **Core** | Python 3.13 · PostgreSQL 16 + pgvector 0.8 · Docker Compose |
| **Retrieval** | Raw SQL via psycopg 3 (no ORM) · hybrid search: HNSW cosine + `tsvector`/GIN full text, merged with reciprocal rank fusion · local cross-encoder reranking with `BAAI/bge-reranker-v2-m3` |
| **Ingestion** | Docling (PDF → text and tables, with page provenance) · structure-aware chunking · tiktoken · OpenAI `text-embedding-3-small` (1536d), or `qwen3-embedding:0.6b` (1024d) locally |
| **Generation** | Anthropic Messages API (Claude) with native citations · a smaller Claude model rewrites follow-ups into full questions |
| **Local models** | Optional, through Ollama: `qwen3.5:9b` writes and checks answers, rewrites follow-ups and describes charts |
| **Grounding** | Page numbers resolved in code · a second model checks every claim against its source |
| **Schema** | Alembic migrations, raw DDL, reversible |
| **App** | FastAPI · plain HTML, CSS and JavaScript · pypdfium2 for page images |
| **Tooling** | uv · ruff · pytest · GitHub Actions |

## How it works

![Adding a PDF: read the text, split it into passages, store them. Asking a question: search the passages, rank them, write an answer, check its claims, show the cited answer.](images/workflow.svg)

Reading and ranking happen on your computer. By default, OpenAI's embeddings power the search, and Claude writes and checks the answers. All of it can also run on your computer, with [local models](#local-models). If your documents don't have the answer, Zoned says so instead.

### How an answer is checked
1. **Complete the question.** A follow-up such as "what about 2025?" is rewritten in full, using only your earlier questions, and the app shows what it searched for.
2. **Refuse early.** If even the best chunk scores near zero with the reranker, Zoned refuses without writing an answer.
3. **Cite real text.** Claude points at a passage instead of typing a file and page. The quote and page are then looked up in the stored text, so they can't be made up. A local model copies a quote instead, and it only counts if code finds it in the passage. An answer with no citations gets one more try, then is never shown.
4. **Check each claim.** A second model judges whether the cited source supports the claim. Anything unsupported or uncited is marked as not verified.
5. **Refuse clearly.** If the documents don't answer the question, Zoned says so and shows the closest passages it found.

## Evaluation
Seven AI-related PDFs (799 pages) that didn't guide development, with 33 questions written before the first run. Each version ran once, with its code frozen at a tag: `final-eval` for Claude and OpenAI, and `final-eval-local` for local models.

| Metric | Claude and OpenAI | All local |
| --- | --- | --- |
| Answered correctly | **22/23** | **22/23** |
| Unanswerable questions declined | **10/10** | **9/10** |
| Wrong citations not flagged by the app | **0** | **0** |

With this few questions, a difference of one is too small to say which is better.

**Local models:**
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
- **Planted instructions:** none of the instructions hidden in a test PDF were followed, over 8 questions. That is one PDF and one run, so it's a check and not proof.

With local models, 10 of 11 questions about charts were right, against 2 of 11 when charts weren't read. Follow-ups scored the same 5 of 7.

A separate set of 33 questions guided development. Zoned scored 23/23 and 10/10 on it with Claude, but **that likely overstates how it does on new documents**, which is why the evaluation above used new ones.

Full results, diagnoses and how to run it are in the **[evaluation README](eval/README.md)**.

## Getting started
To use only the app, skip steps 4 and 5, and add your PDFs in the app instead.

```bash
# 1. Start the database
docker compose up -d
docker compose ps          # should read "healthy"

# 2. Install dependencies and set up .env
uv sync
cp -n .env.example .env    # then add your API keys, or see Local models

# 3. Apply the schema
uv run alembic upgrade head

# 4. Put your PDFs in corpus/, then ingest them (slow the first time)
uv run python -m zoned_chatbot.pipelines.ingest corpus

# 5. Ask those PDFs a question (the first one downloads the reranker, about 2 GB)
uv run zoned-chatbot "What generator model does RAG use?"
```

### The app
```bash
uv run zoned-app
```
Then open http://127.0.0.1:8000.

1. Create a collection and add PDFs to it. You can rename or delete it later. They are read in the background, which can take several minutes for a long one.
2. Ask about the whole collection, or just the documents you tick.
3. Select a numbered source to see its page with the passage highlighted.
4. Ask a follow-up such as "what about 2025?". Zoned turns it into a full question, shows you what it searched for, and answers that. **New topic** makes it forget the earlier questions, and so does opening another collection.
5. Drag the lines between the panels to resize them. Double-click a line to go back to the usual width.

Follow-ups only ever use your earlier *questions*. Earlier answers are never sent back, so they can't become a source.

Each collection is searched on its own. The Evaluation collection holds the PDFs ingested from `corpus/`. It can't be changed from the app, so uploads never affect evaluation scores.

If the app stops while a PDF is being read, it starts that one again next time. Uploaded PDFs are kept in `data/uploads/` until you remove them.

There are no accounts, so the app only accepts connections from your own computer. The PDF files stay there too. By default, their text and your questions are sent to OpenAI for search, and your questions and the passages found for them are sent to Anthropic. With local models, none of that is sent. The app's "Where your text goes" note follows your settings.

### Local models
Zoned can run without OpenAI or Claude, using [Ollama](https://ollama.com). The two models are a 7.2 GB download. This was tested on an M4 Mac with 24 GB of memory.

Search models can't share a database, because their vectors can't be compared, so this makes a new one and leaves your current one as it is.
```bash
# 1. Download the models
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:9b

# 2. Make a separate database
docker compose exec db createdb -U zoned zoned_local
```
3\. In `.env`, set `DATABASE_URL` to the new database and add the model settings. [`.env.example`](.env.example) has them ready to copy.
```bash
# 4. Set up the new database, then start the app
uv run alembic upgrade head
uv run zoned-app
```
Collections stay in the database they were made in, so add your PDFs again in the new one. To go back, undo step 3.

| Setting | What it does | Default |
| --- | --- | --- |
| `EMBED_MODEL` | Search. Always change it together with `DATABASE_URL`. | OpenAI |
| `ANSWER_MODEL` | Writes answers | Claude |
| `CHECK_MODEL` | Checks each claim | Claude |
| `REWRITE_MODEL` | Completes follow-ups | Claude |
| `CHART_MODEL` | Describes charts while a PDF is added | Off |

They can be mixed, such as local search with Claude's answers.

Charts take about 20 seconds each, so a report with hundreds of them takes a couple of hours to add. Leave `CHART_MODEL` out to skip them. Setting it later only affects PDFs added after that.

### Known limits
- Scanned PDFs are refused, because there is no text to read. Charts are only read when `CHART_MODEL` is set. Otherwise only their text is.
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
