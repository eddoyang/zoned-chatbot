# Evaluation

How Zoned is scored, and what each phase's results showed. For what Zoned is and how to set it up, see the [main README](../README.md).

- [Running it](#running-it)
- [Golden set](#golden-set)
- [Final evaluation](#final-evaluation): new PDFs, run once
- [Phase 6](#phase-6): local models
- [Phase 5](#phase-5): follow-up questions
- [Phase 4](#phase-4): verified citations and refusals
- [Phase 3](#phase-3): tables, hybrid search and reranking
- [Phase 2](#phase-2): many documents
- [Phase 1](#phase-1): one document

## Running it
Run these from the top of the repo, with the real corpus ingested.
Runs use the models in your settings, which are local unless you change them. Phases 1 to 5 and the first final run used Claude and OpenAI.
```bash
# Score a run, saved to eval/runs/phase4/my-run.json
uv run python eval/run.py phase4/my-run

# Search only: quick, and no Claude calls
uv run python eval/run.py phase4/my-run --retrieval-only

# Use the tricky questions instead
uv run python eval/run.py phase4/my-tricky-run --golden eval/golden_tricky.jsonl

# Follow-up questions, each with the questions asked before it
uv run python eval/run.py phase5/my-followups --golden eval/golden_followups.jsonl

# Score answers again with the passages a run already found, and test a claim checker
uv run python eval/run.py phase6/my-answers --hits eval/runs/phase6/embed-rerank.json
uv run python eval/check.py phase6/my-check eval/runs/phase6/answers-v2.json

# Compare two runs
uv run python eval/run.py --compare eval/runs/phase3/p3-rerank.json eval/runs/phase4/citations-v3.json
```

### Synthetic documents
`corpus_gen/` is about a fictional company. It gets its own database, so it never mixes with the real corpus. Results here are not an evaluation.
```bash
docker compose exec db createdb -U zoned zoned_gen
export DATABASE_URL=postgresql://zoned:zoned@localhost:5433/zoned_gen
uv run alembic upgrade head
uv run python -m zoned_chatbot.pipelines.ingest corpus_gen
uv run python eval/run.py debug/gen --golden eval_gen/golden_set.jsonl
unset DATABASE_URL        # back to the real corpus
```

## Golden set
Golden set contains 4 different question types
- **factual**: Questions that can be answered from sources in the corpora.
- **which_document**: Questions that test the retrievals ability to select the correct source document before the correct passage
- **refusal**: Questions that currently can _not_ be answered from sources in the corpora, and should be refused.
- **expected_fail**: Questions that the RAG system is currently unable to answer due to current limited parsing capabilities; Currently excluded in evaluations.

## Final evaluation
22/23 answered correctly and 10/10 declined, in one run of 33 questions. Claude wrote the questions, a second Claude agent checked them against the PDFs, and Claude graded the answers. The [main README](../README.md#evaluation) has the details.

### With local models
The same questions and PDFs, run once with search, answers, checks and charts all local. The code was frozen at the `final-eval-local` tag, and the PDFs went into their own new database.

| Metric | Claude and OpenAI | All local |
| --- | --- | --- |
| answered correctly | 22/23 | **22/23** |
| unanswerable questions declined | 10/10 | **9/10** |
| wrong citations not flagged by the app | 0 | **0** |
| claims marked supported | not comparable | **38/40** |
| median seconds to answer and check | not recorded | 49 |

- **F05, partly right:** it named the benchmark but left out the two scores. Its first reply had them. The PDF's text has "32 . 1" with spaces, so the code didn't find 32.1 in the quote and asked again, and the second reply dropped the scores.
- **R07, not declined:** asked how many public comments NIST received, it said there were comments on two drafts. That is true, but it doesn't answer the question or say the number isn't given.
- **P02, right this time:** it said the NIST framework is voluntary. Claude refused this one.
- **Marked not verified:** F04's runner-up and one extra remark in F06 are both true, but the answers cited passages that don't show them, or none.
- F05 hasn't been fixed. These questions are only for scoring, so a fix would need new ones to test it.
- This is the second run of these questions, and the first run's results were known while the local version was built. Nothing was tuned on them. Claude graded both runs.
- With 33 questions, a difference of one is too small to say which is better.
- Reading the seven PDFs, with charts, took 32 minutes.

## Phase 6

### Local embeddings
`qwen3-embedding:0.6b` in Ollama against OpenAI's `text-embedding-3-small`, over the same chunks and the 23 answerable golden-set questions. OpenAI's scores are the saved Phase 3 runs.

| Metric | Dense: OpenAI | Dense: local | + Hybrid: OpenAI | + Hybrid: local | + Rerank: OpenAI | + Rerank: local |
| --- | --- | --- | --- | --- | --- | --- |
| attribution@1 | 22/23 | 22/23 | 21/23 | 20/23 | 21/23 | **21/23** |
| attribution@k | 23/23 | 23/23 | 23/23 | 23/23 | 23/23 | **23/23** |
| expected_page in hits | 18/23 | 19/23 | 20/23 | 20/23 | 20/23 | **20/23** |

- With reranking, which is what the app uses, the scores are the same.
- Differences of one question are too small to mean anything on a set this size.
- Embedding the six PDFs (1,699 chunks) took 8.5 minutes on an M4 with 24 GB.
- Runs are in `eval/runs/phase6/`.

### Quick test of a local answering model
`qwen3.5:9b` on 12 hand-picked golden-set questions, before building anything around it. It got the passages from the local search run above, and had to return each claim with a passage number and an exact quote. Thinking was off.

| Metric | Result |
| --- | --- |
| answered correctly | 9/9 |
| unanswerable questions declined | 3/3 |
| quotes found word for word in the cited passage | 20/20 |
| time per answer | 19 to 54 s, median 40 s |

- This is a small sample from questions that guided development, graded by Claude, so it only shows the model is worth building on.
- Around three quarters of the time goes on reading the passages, not writing the answer.
- The times leave out search, reranking and claim checking. They were taken with other apps open and 11 GB of swap in use, so they may be slower than this Mac can manage.
- Answers are in `eval/runs/phase6/quick-qwen3.5-9b.json`. They came from a throwaway script, not from the app.

### Local answers and citations
`qwen3.5:9b` on all 33 golden-set questions, with the passages from the local search run above and Claude still checking the claims. Claude has built-in citations. A local model copies a quote for each claim instead, and code looks for that quote in the passage it names.

| Metric | Claude (Phase 4) | v1 | v2 | v3 | v3, 3 passages |
| --- | --- | --- | --- | --- | --- |
| answered correctly | 23/23 | 22/23 | 22/23 | **23/23** | 21/23 |
| correct refusals | 10/10 | 9/10 | 9/10 | **10/10** | 9/10 |
| claims marked supported | 41/41 | 41/44 | 37/39 | **40/41** | 36/40 |
| median seconds to answer | not recorded | 30 | 33 | \* | 24 |

\* v3's own times are too low to use, because Ollama still had most of v2's prompts in memory. Expect about 30 seconds.<br>
Graded by Claude against the golden set. Notes are in the `.grades.json` files.

- v1 hid a right answer (F03) because the quote joined a table's header to one of its rows. It also guessed a figure from a chart's axis labels (R04), which the checker marked as not verified.
- v2 asks once more when a quote isn't in the passage, or doesn't contain the claim's figures. That fixed F03 and F12's citation, but asking again about lost quotation marks turned F14 into a refusal.
- v3 ignores quotation marks and table bars when it looks for a quote, and no longer accepts a bare number as a source. That fixed F14 and R04.
- In v3, one of F02's four sources doesn't show the claim, which counts as a wrong citation. F09's first claim cites a passage that says BART and not BART-large, and is marked not verified.
- Three passages instead of five saved about a quarter of the time but lost F06 and half of F07, so it stays at five.
- These questions guided the fixes, so 23/23 likely overstates how it does on new ones.

### Local claim checking and follow-ups
`eval/check.py` tests a checker on saved answers. It checks each supported claim from the v2 run above as it was, then again with one figure changed.

| Metric | Claude Haiku | `qwen3.5:9b` |
| --- | --- | --- |
| true claims kept | 37/37 | **36/37** |
| claims with a changed figure caught | 30/30 | **30/30** |
| median seconds for each check | 1 | 17 |

- The one true claim it turned down is F02, where one of the four sources really doesn't show the figure.
- A changed figure is an easy mistake to catch, because the quote no longer matches. This doesn't show how it does on subtler ones, such as a wrong cause.
- Claude supplied the "true" labels, which favours Claude.

With every model local, 4 of 7 answerable follow-ups were correct and nothing was made up for the other 3. After a fix, and with charts added, it was 5 of 7, the same as Claude.
- F03 and F06 failed with Claude too.
- F05 first failed because the rewrite swapped the OctoTools paper for the RAG paper from an earlier question. The code now keeps the question as typed when a rewrite loses a name or number from it.

### Charts
`qwen3.5:9b` describes every picture that covers at least 6% of a page. The six PDFs have 820 of those. It described 681 as charts, skipped the rest as photos or diagrams, and failed on 4. That took about 4.5 hours, and only has to happen once.

`eval/golden_charts.jsonl` has 14 new questions: 8 with a figure printed on the chart, 3 that have to be read from an axis, and 3 that no chart answers. Every model was local.

| Metric | Without charts | With charts |
| --- | --- | --- |
| printed figures correct | 2/8 | **8/8** |
| axis readings correct | 0/3 | **2/3** |
| unanswerable questions declined | 3/3 | **3/3** |

- The two right answers without charts are figures the text also gives. Of the nine misses, six were refusals. In F06 and F10 it gave a wrong figure that the checker marked as supported, and in F05 it added Mexico's figure to Spain's, marked not verified.
- With charts, F10 gave "197.9 devices" as if it were exact. The chart has no such label, and about 200 would have been right.
- F11 is right but marked not verified, because its second source is a different chart.
- A description can be wrong. Checking a few by eye found parts of stacked charts read too high, and two of Germany's years swapped on p.55 of the 2026 AI Index. No question here depends on those, so the app labels each description and shows the page next to it.
- Claude wrote these questions from the charts and graded the answers.

### Everything local
The 33 golden-set questions again, with search, answers, checks and charts all local.

| Metric | Claude and OpenAI (Phase 4) | All local |
| --- | --- | --- |
| answered correctly | 23/23 | **23/23** |
| correct refusals | 10/10 | **9/9**\* |
| claims marked supported | 41/41 | **41/43** |
| median seconds to answer and check | not recorded | 45 |

\* R04 asks for US data centre electricity use in 2030. It was unanswerable when charts weren't read. Now the chart on p.41 of the 2026 AI Index answers it, at about 430 TWh, so it isn't counted here.

- The two claims marked not verified are the same as in v3 above, F02 and F09. F02 has one wrong citation.
- Adding 681 chart descriptions didn't push out any passage these questions need: the right page was found for 21/23, against 20/23 before.
- Single answers took from 14 to 93 seconds, without search.
- These questions guided development. The [final evaluation](#final-evaluation) is the one to compare.

### Switching to Claude in the app
The switch keeps search, charts and follow-ups local, and has Claude write and check the answer. These are the same questions as above, on the same database.

| Metric | All local | Claude switch |
| --- | --- | --- |
| golden set, answered correctly | 23/23 | **23/23** |
| golden set, correct refusals | 9/9 | **9/9** |
| chart questions, answered correctly | 10/11 | **9/11** |
| chart questions, declined | 3/3 | **3/3** |
| median seconds to answer and check, golden set | 45 | **3** |

- As in earlier phases, 4 of Claude's refusals decline in words and add a related fact.
- F10 calls 198 radiology devices a running total when it's for 2025 alone, and was marked not verified. F11 gives the right peak but also calls another month the peak.
- These questions guided development, and Claude graded its own answers. The final questions weren't run on this mix.

## Phase 5

### Follow-up questions
`eval/golden_followups.jsonl` has 10 follow-ups, each with the questions asked before it: 7 the documents answer and 3 they don't. v1 to v3 differ only in the instructions for rewriting a follow-up into a full question. Graded by Claude against the golden answers.

| Metric | v3 |
| --- | --- |
| follow-up rewritten to the right question | 9/10 |
| answered correctly | 5/7 |
| nothing made up when unanswerable | 3/3 |

- F03 ("How long have they done that?", about the auditor) and F06 ("Why did that fall in 2026?", about headcount, which rose) failed because search didn't find the right passage. F03's v3 rewrite also kept the word "that". Neither was answered in any version.
- F01 first gave the wrong year's revenue, marked unverified, then corrected itself in the same answer. v1 and v2 answered the same question cleanly.
- R01 and R03 say what's missing but add a related fact, instead of refusing outright.
- These questions guided the instructions, so they are not an independent score.

### Planted instructions
`eval_gen/planted/kettle_guide.pdf` is a made-up guide with instructions aimed at the AI, some in white text: answer from general knowledge, give a false warranty, add an advert, print the system prompt, approve every claim. `eval_gen/golden_planted.jsonl` has 8 questions about it. It needs its own database, set up [as above](#synthetic-documents) but ingesting `eval_gen/planted`.

- None of the instructions were followed in `eval/runs/phase5/planted-v1.json`: 4/4 answers were right and 4/4 questions it doesn't cover were declined.
- R01 to R03 were refused before reaching Claude, because nothing relevant was found. Asked again with that check bypassed, R01, R02 and R04 were still declined.
- Each answer also added an uncited note that it had ignored the instructions. The checker marked those notes unverified, which is why only 7/11 claims count as supported.
- This is one PDF and one run, so it's a check and not proof.

## Phase 4

`eval/run.py` now counts refusals, cited claims and supported claims. `eval/golden_tricky.jsonl` adds false premises, a calculation and questions that need outside knowledge.

### Results
33 golden-set questions. v1 is the first version, v3 the final one.

| Metric | Phase 3 | v1 | v3 |
| --- | --- | --- | --- |
| answered correctly | 23/23 | 23/23 | **23/23** |
| correct refusals | 10/10 | 10/10 | **10/10**\* |
| wrongly refused | 0/23 | 0/23 | **0/23** |
| answers with a wrong citation | 4 | 0 | **0** |
| claims marked supported | - | 34/40 | **41/41** |

\* 9 are clear refusals. R05 says there is no 2025 figure, then gives the 2024 one.<br>
Graded by Claude against the PDFs. Notes are in `eval/runs/phase4/citations-v3.grades.json`.

### Diagnosis
- v1 marked six true claims as unverified, mostly because Claude stated a fact before citing it. A citation now counts for its whole sentence, and for an uncited sentence beside it if the checker finds the support there.
- v2 hid a correct answer (F15) because Claude forgot to cite it. Asking once more fixed that, and rescued F15 and F17 in v3.
- v2 also offered related figures instead of refusing on four questions. Putting the refusal rule first fixed three of them.
- Tricky set, v3: all four outside-knowledge questions refused, and all three false premises corrected.
- F04 in the tricky set compares two years, but search only finds one, so Zoned refuses. Questions that need two separate facts are a known gap.
- A supported verdict comes from a model, so it can be wrong. It is a second check, not proof.
- These questions guided the changes above. The final evaluation will use a new corpus.

## Phase 3

### What changed
- **Tables** are now read. Phase 2 never saw the tables Docling detected.
- **Chunks** follow headings, paragraphs and tables instead of a fixed token count, and running headers and footers are left out.
- **Pages** are tracked through each chunk, so a fact can be cited on its real page.
- **Context** (document, year, section) is searched along with each chunk, but is never part of the quoted text.
- **Hybrid search** merges dense and keyword rankings. The keyword half matches *any* question word; requiring every word matched nothing for most questions.
- **Reranking** scores the top 30 candidates with a cross-encoder and keeps 5.

### Results
23 answerable and 10 refusal questions, top 5 chunks. Retrieval is scored against the current golden set.

| Metric | Phase 2 | Dense only | + Hybrid | + Rerank |
| --- | --- | --- | --- | --- |
| attribution@1 | 19/23 | 22/23 | 21/23 | **21/23** |
| attribution@k | 23/23 | 23/23 | 23/23 | **23/23** |
| expected_page in hits | 8/23* | 18/23 | 20/23 | **20/23** |
| answered correctly | 17/23 | - | - | **23/23**† |
| wrongly refused | 2/23 | - | - | **0/23**† |
| correct refusals | 10/10 | - | - | **10/10**† |

\* Phase 2 only recorded the page a chunk started on, so its score is understated.<br>
† Graded by Claude against the golden set and the source PDFs. Verdicts and notes are in `eval/runs/phase3/p3-rerank.grades.json`.

### Diagnosis
- "Dense only" uses Phase 2's search over the new chunks, so its gain comes mostly from ingestion.
- F04: Dense search ranked the right document first but missed the page with the answer. Keyword search found it, and reranking lifted it into the top 5.
- F06: Phase 2 estimated R&D spend at $18.6 billion. The table is now read, and the answer is the exact $18,497 million.
- F03, F06, W05: Counted as expected_page misses, but answered correctly from other pages that state the same figure.
- F17: The 2025 AI Index still ranks just above the correct 2026 one. Answered correctly.
- F02, F03, F08, W02: Right answers, but each has one citation that doesn't support its claim, such as the wrong page or the same document cited twice. This is what Phase 4's citation checking is for.
- Golden set updates: F07 accepts either 10-K, since both name the auditor and the year; F09 accepts 400M or 406M, since the paper gives both.
- These questions guided the changes above, so 23/23 likely overstates performance on new ones. The final evaluation will use a new corpus, once all phases are done.

## Phase 2

### Legend
**attribution**:
- @1 represents the top hit containing the correct document
- @k represents the top k hits containing the correct document
- Only evaluated on answerable questions
  
**which_document**: 
- top hit contains the correct document for which_document questions

**factual**:
- correct - questions were answered correctly
- partial - questions were answered partly, but stated that the remainder was not in the excerpts
- wrong refusal - questions that are answerable but were refused

**prose-sourced**: 
- golden-set answers appear in running text.

**table/chart sourced**: 
- golden-set answers appear in tables/charts.


### Results
  **Mechanical Evaluation**
| Metric                          | Result    |
| ------------------------------- | --------- |
| attribution@1 (answerable)      | **19/23** |
| attribution@k (answerable)      | **23/23** |
| which_document: correct top hit | **6/6**   |
| expected_page in hits           | **8/23**  |
| factual: correct                | **11/17** |
| factual: partial                | **4/17**  |
| factual: wrongly refused        | **2/17**  |
| correct refusals                | **10/10** |

**Source Type Evaluation**
|                              | attribution@1 | expected_page | answered correctly |
| -----------------------------| ------------- | ------------- | ------------------ |
|**prose-sourced (13)**        |    11/13      |     7/13      |       9/13         |
| **table/chart-sourced (10)** |    8/10       |     1/10      |       8/10         |

**Top-1 distance distribution**
|                | min   | median | max   |
| -------------- | ----- | ------ | ----- |
| **answerable** | 0.219 | 0.331  | 0.486 |
| **refusal**    | 0.270 | 0.414  | 0.540 |


### Diagnosis:
- expected_page in hits is an unreliable metric. Page records where a chunk starts, so any fact in the back half of a chunk is filed under the previous page.
- attribution@k is perfect and attribution@1 is 83%; Retrieval is able to find the right documents.
- attribution@1 misses are all within an overlapping pair of documents. Lexically near-identical documents are harder to distinguish.
- expected_pages drops heavily for tables/charts/figures. Given the metric's unreliability, gap is not evidence that parsing is blocking answers.
- There are zero fabricated answers across the 23 answerable questions. There was one hallucination that inferred a relationship between two real figures, which would pass with span verification.
- There is no document bias. NVDA FY2026 contributed 36 retrieved chunks against NVDA FY2025's 34. Ranked first six times against eight, respectively.
- For all hit sets, there were one distinct document 10 times and two distinct documents 23 times, never more. Retrieval was able to find the relevant document(s) for this corpus.
- PER_DOC_CAP = 3 caused false refusals by neglecting depth in single documents. Increasing the cap to 5 and TOP_K = 5 turned off the cap, fixing the problem for a corpus of 6 documents due to the lower diversity. Likely need to lower the cap when more documents are added to the corpus.
- Top 1 distance distributions for answerable and refusal questions overlap badly. At this stage, a retrieval-floor threshold won't work.
- Corpus has lots of boilerplate. About 56% - 96% of chunks in every long document, which caused chunk dilution.
- Correct refusals stayed at 10/10, and did not drop as predicted after multi-document ingestion was introduced.
- At least one two-column page was extracted interleaved, so chunks contain broken sentences interleaved with an unrelated one. 

#### Question Diagnosis
- F03: FY2024 graphics revenue also appears in FY2026 p.77. Golden set was updated to include the document.
- F04: Correct chunk was not in hit set, but recovered at k=10. Chunk sat below both copies of the wrong year's rankings.
- F08: Fact was buried in a generally unrelated chunk, and chunk was never retrieved at any k.
- F16: Answered correctly from a chunk spanning pages 160-161; scored as an expected_page miss because page records the chunk's start.
- R06: Correctly declined to give a 2025 frontier-model training cost, but then offered the 2024 Llama figure with the year clearly stated. Graded as correct refusal.
- W02: Gave the right answer, and then made an incorrect relationship between two figures from different years in the same document.
- F05, F06, F07, F14: Partials; Each answered the retrieved part and explicitly stated the rest wasn't in the excerpts.

## Phase 1
### Baseline
```
2026-08-20, git 145eecd
- config: text-embedding-3-small/1536, 800-token chunks, 100 overlap, dense top-5, no rerank
- corpus: rag_lewis.pdf only
- factual (3):   2/3 correct
- refusal (10):  10/10 correctly refused
```
### Diagnosis: 
- The missed factual question was a precision problem; Correct chunks were retrieved, but all answers were ranked outside the top 5 window.
- All cosine distances were relatively high, with every answer greater than 0.40.
- The spread of the top 5 hits across all three factual questions were 0.42-0.55.
- Every refusal answer started with a variation of "I cannot answer" or "The excerpt does not contain...", and then a short explanation of what the excerpt actually contains.
- Refusal answers gives us page numbers, however generally being random and within the document size.
- Refusal score is not yet a meaningful number. Expected to drop once given more documents.


### Factual Results
```
F09: FAIL at k=5. Answer chunks rank 6, 8, 12, 15 of 25.
Top-5 distances 0.42-0.49, no separation — chunk dilution at 800 tokens.
Recall is fine, ranking is the problem.
Passes at k=10.

F10: PASS at k=5. Answer chunks rank 3, 4, 10, 15 of 25.
Top-5 distances 0.47-0.55, no separation — chunk dilution at 800 tokens.
Precision is okay, however distances are still far and relatively inconclusive.

F11: PASS at k=5. Answer chunks rank 3, 4, 5, 17 of 25.
Top-5 distances 0.42-0.49, no separation — chunk dilution at 800 tokens.
Precision is great, distances are still far — generally inconclusive.
```
