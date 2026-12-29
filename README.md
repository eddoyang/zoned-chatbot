# Zoned

[![CI](https://github.com/eddoyang/zoned-chatbot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eddoyang/zoned-chatbot/actions/workflows/ci.yml)

A Retrieval-augmented generation (RAG) that answers questions grounded solely in a set of user uploaded documents, with an explicit refusal when the answer isn't there.

--- 
## Vision
The primary goal of Zoned is reducing hallucination: A system that answers only from the documents it's given, and says "not in the documents" instead of outputting something plausible when the answer isn't even there. Handing an LLM a question and letting it answer from memory allows it to confidently make things up; LLM's are trained to be helpful, and "I don't know" fights that instinct. In order to stop this instinct, the retrieval must be grounded and verified before outputting any answers.

Retrieval is implemented in raw SQL over PostgreSQL + pgvector, not hidden behind a framework or an ORM. Implementing the retrieval layer directly in SQL instead of reaching for a library enables me to specifically build everything into one Postgres database, allowing me to debug retrieval and grounding problems directly how I want to. Layer by layer, this has let me build Zoned into a hybrid-search RAG system with cross-encoder reranking and verified citations. Raw SQL is also a deliberate architectural choice for this project, allowing me to build SQL fluency.

## Tech stack

**Core** — Python 3.13 · PostgreSQL 16 + pgvector 0.8 · Docker Compose

**Retrieval** — raw SQL via psycopg 3 (no ORM) · hybrid search: HNSW cosine +
`tsvector`/GIN full text, merged with reciprocal rank fusion · local
cross-encoder reranking with `BAAI/bge-reranker-v2-m3`

**Ingestion** — Docling (PDF → text and tables, with page provenance) ·
structure-aware chunking · tiktoken · OpenAI `text-embedding-3-small` (1536d)

**Generation** — Anthropic Messages API (Claude) with native citations · a smaller
Claude model rewrites follow-ups into full questions

**Grounding** — page numbers resolved in code · a second model checks every claim
against its source

**Schema** — Alembic migrations, raw DDL, reversible

**App** — FastAPI · plain HTML, CSS and JavaScript · pypdfium2 for page images

**Tooling** — uv · ruff · pytest · GitHub Actions

## How it works

```mermaid
flowchart TD
    subgraph add ["Adding a PDF"]
        pdf(["PDF"]) --> parse["Read text, tables and pages<br/><i>Docling, on your computer</i>"]
        pdf -- "no readable text" --> scan(["Refused"])
        parse --> embed["Split into passages, make vectors<br/><i>OpenAI</i>"]
        embed --> db[("Postgres<br/>+ pgvector")]
    end

    subgraph ask ["Asking a question"]
        question(["Question"]) -- "follow-up" --> rewrite["Rewrite in full<br/><i>Claude</i>"]
        question --> search["Search by meaning and keyword<br/><i>OpenAI, Postgres</i>"]
        rewrite --> search
        search --> rerank["Rerank, keep the best 5<br/><i>on your computer</i>"]
        rerank --> answer["Answer from those passages<br/><i>Claude</i>"]
        rerank -- "nothing relevant" --> refused(["Not in your documents"])
        answer -- "no answer or no citations" --> refused
        answer --> check["Check each claim<br/><i>a second Claude model</i>"]
        check --> shown(["Answer with numbered sources"])
    end

    db --> search
```

### How an answer is checked
1. **Complete the question.** A follow-up such as "what about 2025?" is rewritten in full, using only your earlier questions, and the app shows what it searched for.
2. **Refuse early.** If even the best chunk scores near zero with the reranker, Zoned refuses without asking Claude.
3. **Cite real text.** Claude points at a passage instead of typing a file and page. The quote and page are then looked up in the stored text, so they can't be made up. An answer with no citations gets one more try, then is never shown.
4. **Check each claim.** A second model judges whether the cited source supports the claim. Anything unsupported or uncited is marked as not verified.
5. **Refuse clearly.** If the documents don't answer the question, Zoned says so and shows the closest passages it found.

## Evaluation
Run once on seven AI-related PDFs (799 pages) that Zoned had never seen, with 33 new questions written before the run and the code frozen at the `final-eval` tag.

| Metric | Final |
| --- | --- |
| Answered correctly | **22/23** |
| Unanswerable questions declined | **10/10** |
| Answers with a wrong citation | **0** |

- **The miss:** asked what penalties apply for not following the NIST AI framework, Zoned refused instead of saying that the framework is voluntary. Search had ranked that passage first.
- **Declined, with extras:** 4 of the 10 said the answer wasn't in the documents, then added related facts from them. The script's own count is 6/10, because it only recognises the standard refusal message.
- **An unverified remark:** one correct answer (F04) added a true side remark, but the passages it cited don't show it. The app marked it as not verified, so it isn't counted as a wrong citation.
- **Limits:** this is one run of 33 questions. Claude wrote them, a second Claude agent checked them against the PDFs, and Claude graded the answers. None of them need facts from two separate places, which is a known weak spot.

The PDFs are listed in [`corpus_final/SOURCES.md`](corpus_final/SOURCES.md), the questions are in `eval/golden_final.jsonl`, and the answers and grades are in `eval/runs/final/`.

Two smaller tests cover follow-ups and hidden instructions:
- **Follow-ups:** 5 of 7 answerable follow-ups were correct, and nothing was made up for the 3 that the documents don't cover. Both misses came from search not finding the right passage.
- **Planted instructions:** none of the instructions hidden in a test PDF were followed, over 8 questions. That is one PDF and one run, so it's a check and not proof.

A separate set of 33 questions guided development. Zoned scored 23/23 and 10/10 on it, but **that likely overstates how it does on new documents**, which is why the evaluation above used new ones.

Full results, diagnoses and how to run it are in the **[evaluation README](eval/README.md)**.

## Getting started
To use only the app, skip steps 4 and 5, and add your PDFs in the app instead.

```bash
# 1. Start the database
docker compose up -d
docker compose ps          # should read "healthy"

# 2. Install dependencies and set up .env
uv sync
cp -n .env.example .env    # then add your API keys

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

There are no accounts, so the app only accepts connections from your own computer. The PDF files stay there too, but their text and your questions are sent to OpenAI for search, and your questions and the passages found for them are sent to Anthropic.

### Known limits
- Scanned PDFs are refused, because there is no text to read. In charts, only the text is read, not the lines or bars.
- Questions that need two separate facts, such as comparing two years, can fail because one search may not find both.
- Conversations aren't saved. Reloading the page clears them.
- "Verified" is a second model's judgement, so open the source for anything important.

### Tests
```bash
uv run pytest
uv run ruff check .
```
The unit tests cover parsing, chunking, ingestion helpers, retrieval modes, citations, refusals, follow-ups and the app. They don't connect to the database or any API, so placeholder values in `.env` are enough. Database queries and answer quality are not unit tested; `eval/run.py` checks those against the golden set.

CI runs the tests, ruff and a lockfile check on every pull request and every push to `main`.

`corpus_gen/` and `eval_gen/` hold made-up documents and questions for trying things out. The [evaluation README](eval/README.md#synthetic-documents) explains how to use them. The PDFs used for evaluation aren't included in this repo.
