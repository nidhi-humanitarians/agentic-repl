# [Name to be decided]: A Code-REPL Agent for Multi-Step Question Answering over Very Large Document Collections

*Research plan, version 5, 2026-11-23. Replaces version 4 (kept as `RESEARCH_PLAN_v4.md`).*

*Status 2026-12-06: phase 1 finished. Results and the departures from this plan are in §16; full tables are in README.md.*

*Changes since version 4:*
- *Phase 1 only. Training the smaller model is now future work.*
- *DeepSeek through the Particle router runs every system. GLM-5.3 Flash grades short answers (§7.1) and is the cross-model check. Nothing is paid for, subject to the Particle credit check (§14).*
- *Three test sets first; baselines are run after the system works.*
- *Build first; no fixed research question.*
- *Timeline shortened to about 4 weeks.*
- *Full technical design for the index, tools, loop, limits and answer formats.*
- *The name "DocREPL" is dropped. Candidate names are in §13.*

---

## 1. Goal

Build an agent that answers multi-step questions over very large document collections (about 1,800–7,300 pages) by **writing Python code in a persistent session (a REPL)** that holds an index of the collection, instead of putting the documents into the model's context.

**What it should show:**
1. **More accurate than embedding retrieval** with the same model.
2. **Far fewer tokens than putting the whole collection in the prompt.** Cost stays small and stable as collections grow.
3. **Every answer backed by checked citations:** the passages it came from, verified before the answer is accepted.
4. **Generalizes:** one prompt and one set of tools for every dataset; tuned only on validation data; tested once on sealed test sets.

**Target resume line** (numbers filled in from results):
> Built [name], a code-based agent for question answering over 1,800–7,300-page document collections. It combines search tools with recursive model calls in a Python session. It beat embedding retrieval by X points and an RLM-style agent by Y points, used Z× fewer tokens than full-context prompting, and backed every answer with verified citations.

**Approach:** build the system first and get solid numbers. There's no fixed research question. A natural framing is available if wanted (§2).

---

## 2. Background and positioning

- **Long context degrades:** Lost in the Middle, RULER, NoLiMa, OOLONG and Context Rot all show models getting worse as inputs grow long.
- **Embedding retrieval struggles with multi-step questions:** one search on the question's wording often misses later steps. Structured variants help: IRCoT, RAPTOR, GraphRAG, HippoRAG 2.
- **Recursive Language Models (RLM)** (Zhang, Kraska and Khattab, December 2025, arXiv 2512.24601) are the closest prior work.
  - The document is stored as one text variable in a Python session. The model writes code to inspect it and calls sub-models on pieces of it.
  - Reported 91.3% on BrowseComp-Plus with 1,000 documents (6–11 million tokens) using GPT-5.
- **RLMs are spreading:** Prime Intellect's harnesses, LangChain Deep Agents, implementations on Google's Agent Development Kit.
- **Critique:** *When Are Recursive Language Models Useful?* (NeurIPS 2026). On multi-document search, RLMs had no reliable advantage over keyword search, results changed from run to run, and they cost 5.8–15.9× more than the better alternatives. It treats retrieval and RLMs as competing methods chosen per task.

**Positioning:** we keep the RLM loop but put the cheap methods (keyword search, name lookup, grep) **inside** the session as tools the agent chooses between at every step. We also add structured notes and an answer check.
- **Optional framing:** "Can a code-based agent keep RLM's reasoning while matching retrieval's cost and reliability?"
- **Still to do:** a full literature search for prior work that combines RLMs with retrieval or citations, and a reading of the full NeurIPS paper (OpenReview id EP6juBg2Vz).

---

## 3. Constraints

| Constraint | Decision |
|---|---|
| People | One person, able to work close to full time |
| Money | Nothing paid. All model calls through Particle (existing key). Embeddings computed once on a free Colab or Kaggle GPU |
| Model | **DeepSeek version 4.1 Flash** (`deepseek-ai/deepseek-v41-flash-1017`) for every system: the main agent, sub-calls and the checker |
| Judge | **GLM-5.3 Flash** (`z-ai/glm-5.3-flash`) grades short answers (§7.1) |
| Cross-model check | **GLM-5.3 Flash** as the agent, with DeepSeek as the judge |
| Not used | `particle-ai/particle-1`: its training data and cutoff are unknown, so contamination can't be reported |
| Scope | Phase 1 only. Phase 2 (training a smaller model) is future work that needs university GPUs (§12) |

Models on Particle were checked on 2026-11-17. Llama 3.3 70B and Qwen3 8B are **not** available there.

---

## 4. The system

### 4.1 Overview
Four parts:
1. **Setup**, once per collection: builds the indexes.
2. **A persistent Python session (the REPL)**: holds the collection and the tools.
3. **The loop:** passes messages between DeepSeek and the session.
4. **The checker:** tests the final answer.

**How the REPL maps onto the system:**
- DeepSeek is the programmer typing code; the harness is the terminal.
- One turn is one Read–Evaluate–Print cycle.
- Variables persist between turns.
- The collection and intermediate results live in the session, **never in DeepSeek's context**. DeepSeek sees only what it prints.

### 4.2 Setup and indexes (once per collection, no model calls)

**Passages**
- Benchmark collections: use the datasets' own passages as given.
- Uploaded documents (demo): split into chunks of about 200–300 words at paragraph boundaries.
- Every passage gets an ID (`p4821`) and every sentence an ID (`p4821.s3`).

**Keyword index (BM25)**
- **Library:** `bm25s`. It stores precomputed scores as a sparse matrix, so each search is fast. It needs no server or Java, runs inside the session, and has save and load built in.
- **How it works:** an inverted index (for each word, the passages containing it). Passages are ranked by BM25: rare words count more, along with how often they appear and the passage's length.
- **Settings:** standard defaults k1 = 1.5 and b = 0.75. Fixed, never tuned on test sets.
- **Text processing**, applied identically to passages and to queries:
  - put the passage title in front of its text;
  - lowercase;
  - remove accents;
  - split on spaces and punctuation;
  - drop possessive and contraction endings ("Blair's" → "blair");
  - remove a standard English list of 179 common words (`STOPWORDS_EN_PLUS` in `bm25s`), except its single letters other than "a", so "Vitamin D" and "World War I" survive;
  - stem words to their root (Snowball / Porter: "directed" → "direct");
  - **keep numbers;** decimals stay together and thousands commas are removed ("5,830.5" → "5830.5");
  - **keep one-character words.** Confirmed: the `bm25s` default pattern drops them, so we use our own tokenizer.
- **Known gaps:**
  - Common words inside names ("The Who") are lost; grep covers these.
  - Synonyms ("spouse" and "wife") don't match. Embedding search is added only if validation shows these misses matter.

**Alternatives considered**
| Option | Verdict |
|---|---|
| `rank_bm25` | Too slow on large collections; no proper save format |
| SQLite full-text search (FTS5) | Built into Python and supports exact phrases. **Runner-up** |
| Pyserini (Lucene) | Most standard for research papers, but needs Java (awkward on Windows) |
| Tantivy | Fast and supports phrases, but less common |
| Elasticsearch / OpenSearch | A server: overkill at this size |

**Retrieval check (2026-11-23, MuSiQue tuning half, 700 questions, no model calls;** `scripts/retrieval_check.py`**)**

| Query | Gold passages found in top 5 / 10 / 20 | Questions with **all** gold passages in top 5 / 10 / 20 |
|---|---|---|
| The whole question, once | 42% / 51% / 58% | 9% / 16% / 21% |
| One query per step, earlier answers filled in from MuSiQue's decomposition | 82% / 87% / 91% | 60% / 69% / 78% |

The second row uses gold information. It estimates how findable the passages are if the question is broken down perfectly, with one query per step; it is analysis only and not a score any system gets. Build 4.3 s, load 0.4 s, 0.7 ms per search, 12 MB.

**Name index (postponed 2026-11-23).** `grep` already finds exact mentions. Add it only if tuning failures show passages missed because of name variants, and measure the difference. The design, if added:
- Every Wikipedia title, plus names found in the text by spaCy's small English model (minutes on a laptop CPU).
- Close spelling variants ("J. Doe") are matched with `rapidfuzz`.
- Maps each name to the passages that mention it.

**Embedding index:** optional, added later only if needed.

**Storage**
```
indexes/<collection>/<fingerprint>/
    passages.jsonl   bm25/
```
- The fingerprint is a hash of the collection's text. A change triggers a rebuild; otherwise the saved index is reused.
- Built once and reused. Each question gets a fresh worker process that loads the saved index (about 1.2 s), so no state leaks between questions.

### 4.3 Tools in the session
| Group | Function | Purpose | Returns |
|---|---|---|---|
| Find | `search(query, k=10)` | Ranked keyword search | Compact passage objects: ID, title, one-line preview, score |
| Find | `grep(pattern, ids=None)` | Exact text or regular-expression match, over the whole collection or chosen passages | IDs with the matching snippet |
| Read | `read(id)` | The full text of one passage | Text |
| Delegate | `llm(question, text)` | One DeepSeek call on a small piece of text | A short answer |
| Delegate | `llm_map(question, texts)` | The same question over many texts, in parallel | A list of answers |
| Remember | `note(fact, id)`, `notes()` | Record a confirmed fact with its source; list all notes | Confirmation / the list |
| Finish | `submit(answer, ids)` | Hand in the answer with citations; triggers the checks | Accepted, or the reason for rejection |

- **Ordinary Python** (loops, sets, sorting, arithmetic) combines these in one turn. That's the advantage over tool calling without code. Example: `grep("B", ids=grep("A", limit=500))`, the passages that mention both.
- Search results are **compact passage objects** (`.id`, `.title`, `.text`, `.sentences`) that print briefly by default.
- `llm` is a **single call, not a sub-agent** (one level of recursion, as RLM uses in practice).

**Other designs considered**
| Design | Verdict |
|---|---|
| Minimal RLM-style (raw text + sub-calls) | Kept as the ablation (§6) |
| JSON tool calls without code | Rejected: no composition, more turns |
| One combined search function with modes | Rejected: muddier logs |
| Higher-level pipeline functions | Rejected: hides reasoning, drifts toward fitting the benchmark |
| True recursive sub-agents | Rejected: expensive and hard to control |

### 4.4 The loop
1. **Messages:**
   - the system prompt, identical for every dataset;
   - the first user message: the question, any options, and the one-line answer format (§4.7), followed by `[Step 1/15]`.
2. **Action format:** DeepSeek replies with brief reasoning and **one Python block**. The first block in the reply is run.
3. **Execution:** in a **separate process** (our own small worker, not Jupyter: fewer dependencies and full control over what it can reach), so crashes and infinite loops can be killed without breaking the run.
   - **Timeouts:** code is interrupted after 30 s and variables survive. If the interrupt fails, the worker is restarted: variables are lost, notes are kept. Waiting for model calls doesn't count.
   - **Isolation:** the worker has no API key, question files or gold answers. Files, network, processes, threads, `ctypes` and the registry are blocked by a Python audit hook, and imports are limited to a short list. `pyarrow` is kept out because it can open files without triggering the hook. This stops accidents and ordinary misuse. It is **not** a security boundary against code written to break out of Python, and memory use isn't capped. The public demo needs a container.
   - **Repeatable:** fixed random and hash seeds.
4. **Output:** printed output is cut to about **3,000 characters** and returned with the step line, for example `[Step 4/15]`.
5. **History:**
   - kept in full up to a size limit, after which the oldest outputs are shortened;
   - notes are always kept;
   - DeepSeek's separate reasoning field is logged but not sent back (it costs tokens).
6. **Stopping:**
   - `submit` is accepted;
   - or a limit is reached (§4.5), which triggers one final "answer from your notes" call;
   - or the same code repeats 3 times, which counts as stuck: final answer.
7. **Checker:**
   - a format check by code (§4.7);
   - a code check that the cited passage IDs exist;
   - one DeepSeek call: "do these passages together support this answer?"
   - At most 2 rejections are sent back. Then the last answer stands, marked as not passed. Final-answer calls are checked once, and pass or fail is recorded with no retry.
   - The check's tokens count toward the question, but the cap doesn't block it. If it fails twice, the answer is let through and the failure is recorded.

**Every model call goes through the harness.**
- `llm` and `llm_map` in the session send their requests back to the harness. The harness checks limits, calls the API, counts tokens from the API's `usage` field (exact, including reasoning tokens) and returns the answer.
- The session process **does not hold the API key**, so the model's code cannot make uncounted calls.
- Every call is cached by its content.

### 4.5 Limits
**Principle:** tokens are a **measured result**, not a target the model works toward. Caps exist for money and safety, are chosen from data, and rarely trigger.

| Limit | Shown to the model? | Setting | When reached |
|---|---|---|---|
| Steps | **Yes**, the only visible limit (`[Step 4/15]`) | 15 | Final "answer from your notes" call |
| Tokens per question | **No**, apart from one warning at 80%: "You are close to your limit. Submit your best answer soon." | Calibrated (below) | Final-answer call |
| Sub-calls per question | No | Generous, about 200 | The call is refused with a message ("Sub-call budget left: 6; you requested 40"), never quietly cut short |
| Input per sub-call | No | 4,000 tokens | The call is refused with a message to split the text |
| Output per call | No | `max_tokens` on every API call | The API stops generating |
| Time per code block | No | 30 seconds | Interrupted; an error is returned as that step's output |
| Time per question | No | 10 minutes (safety net) | Final-answer call; if that fails, "no answer", scored as wrong |

**Setting the token cap:**
1. **Calibration run:** about 200 questions from the tuning half, with only an emergency cap (for example 300,000 tokens). Record tokens and correctness per question.
2. **Inspect:** the median, 90th and 99th percentile and the maximum, plus accuracy by usage. Very long runs are usually wrong (the agent is lost).
3. **Choose the lower of:**
   - the **accuracy limit:** the lowest cap that would cost under ~0.5 accuracy points on the calibration run;
   - the **money limit:** the most acceptable cost per question, given the total for a test run of ~2,100 questions.
4. **Freeze** the cap, log it in the change log, and use it for every dataset.

**Caching and limits:** calls served from the cache still count against the limits as if new, so a rerun behaves the same as the first run. The logs record both "budget tokens" and "tokens actually paid for".

**Demo:** uses a stricter **time** ceiling (about 2 minutes), because waiting time is what users experience. It answers from its notes and says it ran out of time.

### 4.6 Logging
One JSON Lines record per question:
- ID, answer, scores;
- steps, sub-calls, input and output tokens, cost, seconds;
- checker rejections, citations, and which limit was hit, if any;
- every message, code block and output.

All tables and figures are generated by script from these logs.

### 4.7 Answer formats
- **One system prompt for everything.** Format instructions are tied to the **answer type**, not the dataset, and live in one file:
```python
FORMATS = {
    "short_phrase": "Answer with the shortest phrase possible, not a sentence.",
    "number":       "Answer with a single number only. No units or words.",
    "letter":       "Answer with only the letter of the correct option.",
}
```
- Each dataset adapter declares only `ANSWER_TYPE`, plus its loader and scorer. The instruction goes into the first user message, after the question.
- **`submit` checks the format by code:**
  - a letter must be one of the listed options;
  - a short phrase must be under about 10 words and not a sentence;
  - a number must be readable as a number; units, commas and percent signs are standardized.

  A failure is sent back as a format error. It's mechanical, applied everywhere, and isn't tuning.
- **"I don't know":** allowed for short phrases and numbers (scored as wrong). Multiple choice always picks a best guess.
- **Baselines get identical format instructions**, so no system gains from a different answer style (F1 also penalizes extra words). The one exception is embedding retrieval, which copies HippoRAG 2's published prompt exactly. It also asks for a concise final answer (§5.2).
- **Phase 1 needs only two types:** short phrase (all test sets, MuSiQue validation) and number (DocFinQA validation).
- Long written answers are out of scope; the judge (§7.1) grades short answers only.

---

## 5. Data

*Facts verified 2026-11-14 and 2026-11-17 by downloading the data or querying the Hugging Face API. 1 page ≈ 500 words ≈ 665 tokens.*

### 5.1 Validation (all tuning happens here)
| Set | Size | Use |
|---|---|---|
| **MuSiQue validation, tuning half** (`musique_val_tune`) | 700 questions (2/3/4 steps: 363/221/116) | All tuning. Quick iterations on fixed 100-question subsets; changes confirmed on all 700 |
| **MuSiQue validation, held-out half** (`musique_val_heldout`) | 700 questions (363/221/116) | Scored **once**, after freezing and before the test run, as an overfitting check |
| **DocFinQA validation split** (`docfinqa_val`) | 780 questions over 197 distinct reports | Domain guard (finance, numeric answers). Reports are ~42–514 pages, median ~138 |

**Changed 2026-11-23: MuSiQue validation now comes from the official training split, not the development split.**
- **Why:**
  - MuSiQue builds questions by chaining single-step sub-questions, and the development split reuses them heavily.
  - Of the 1,417 development questions not in the test set, **1,114 share at least one sub-question** with a MuSiQue test question and 1,140 share a supporting passage. Tuning on them would not be independent of the test set.
  - The training split shares **no** sub-questions, **no** supporting passages and **no** identical questions with the test set (measured).
  - Phase 1 trains no model, so using training questions for tuning is allowed. Phase 2 training must exclude these 1,400.
- **Selection** (code `src/arepl/data/musique_val.py`, seed 20261123):
  1. Eligible: no passage of the question, supporting **or distractor**, appears in the test collection: 11,612 of 19,938.
  2. 1,400 questions, stratified to the test set's step mix (51.8% / 31.6% / 16.6%).
  3. The two halves share **no** sub-question and **no** supporting passage, so the held-out half is a real overfitting check.
- **One shared validation collection:** the passages of all 1,400 questions are pooled into one collection (`musique_val`): **16,598 passages, 1.28M words, ~2,570 pages** (measured). Only the questions are split into halves. It's larger than the MuSiQue test collection, so tuning faces an equally hard search problem.

**DocFinQA chunking** (code `src/arepl/data/docfinqa.py`):
- Each distinct report is its own collection.
- Split at blank lines; a "# " heading titles the chunks after it.
- Chunks of about 300 words; a chunk under 50 words absorbs the next block.
- Tables are kept whole up to 600 words; longer ones are split by rows, repeating the header.
- Result: 79,691 chunks, median 222 words; 49 under 50 words; 2,016 over 350 (whole tables).
- All 780 gold answers parse under our numeric rule (7 are yes/no).

**DocFinQA scoring rule (ours; the dataset has no official scorer).**
- *Checked 2026-11-23:*
  - The DocFinQA paper (2401.06915 v3) names no metric, tolerance or rounding rule and links no scoring code. It only says generated code was accepted if its output was correct or "approximately close" to the gold answer.
  - The Hugging Face release has only data files (fields: Context, Question, Program, Answer).
- *Gold answers*, from a sample of 200 validation items:
  - 58% are percentages ("93.5%", "24.69%");
  - 40% are plain numbers ("127.40", "688", ".2");
  - a few are other forms ("no", "$ 108 million").
  - Precision varies, and a few gold answers look noisy (for example "3044%"), as inherited from FinQA.
- **The rule, fixed before any tuning and applied to every system:**
  1. **Parse both answers as numbers:** remove "$", commas, spaces and unit words ("million"); note a trailing "%".
  2. **Allow percentage and fraction to differ by ×100:** for example, a prediction of 0.12 matches a gold answer of 12%.
  3. **Correct** if the prediction, **rounded to the gold answer's number of decimal places**, equals the gold value, **or** the two are within **1% relative difference**.
  4. **Yes/no and other non-numeric answers:** exact match after the HippoRAG 2 normalization.
  5. **Unparseable predictions are wrong.**
- The rule will be documented in the report and released with the code. Any noisy gold answers found are counted and reported, but not fixed.
- DocFinQA is a **validation guard only** in phase 1, so what matters is a consistent, stated rule, not matching a leaderboard.

### 5.2 Test sets (sealed; one run of the frozen system)
All three come from the HippoRAG 2 release (`osunlp/HippoRAG_2`): Wikipedia passages pooled into one collection per dataset.

| Set | Questions | Collection | Kind of question | Memorization risk (no-document score with Llama 3.3 70B) | Role |
|---|---|---|---|---|---|
| **MuSiQue collection** | 1,000 (2/3/4 steps: 518/316/166) | 11,656 passages · 930k words · ~1,860 pages | Multi-step, built to block shortcuts | Medium (26.1) | **Headline.** Reported by number of steps |
| **LV-Eval collection** | 124 | 22,849 passages · 3.64M words · ~7,270 pages (no titles; no gold passages) | Multi-step, with misleading look-alike facts and invented replacement words | Low (6.0) | Largest collection. Confidence interval about ±8 points |
| **HotpotQA collection** | 1,000 (811 linked-fact, 189 comparison) | 9,811 passages · 885k words · ~1,770 pages | Two-step. Many questions are known to be answerable from one passage | High (47.3) | Reported mainly on the **clean subset** |

- **Sizes above measured by our loaders** on 2026-11-23, passage text only. Earlier estimates (964k / 915k words) included titles.
- **Loader checks (all pass):**
  - every MuSiQue and HotpotQA gold supporting passage is in its collection;
  - no question ID or question text is shared between any validation set and any test set.
- **LV-Eval answerability:** for 13 of the 124 questions, the gold answer doesn't appear word-for-word in the collection.
  - 9 of them have all their answer words inside one passage (different order or wording).
  - 4 are only partly present, probably because of LV-Eval's deliberate word replacements.
  - Kept as-is (a property of the benchmark) and reported.
- **Where the questions come from (verified 2026-11-23):**
  - MuSiQue: all 1,000 are from the official development split.
  - HotpotQA: all 1,000 are from the official development split ("distractor" setting), with identical question and answer text; the other 6,405 development questions are unused.
  - Neither test set uses the official training splits, so those stay safe for phase 2 training.
- **Scorer (verified in HippoRAG 2's code, `src/hipporag/evaluation/qa_eval.py`, MRQA-style):**
  - **Normalization:** both answers are lowercased, with punctuation, the articles "a / an / the" and extra spaces removed.
  - **Exact match:** 1 if the normalized strings are identical.
  - **F1:** word overlap between the prediction and the gold answer (precision and recall over words).
  - **Several gold answers:** a question can have more than one. The score is the **best** match among the answer, its aliases (`answer_aliases`; 276 of the 1,000 MuSiQue questions have some) and, for LV-Eval, `gold_ans`.
  - LV-Eval is scored this way here, **not** with LV-Eval's own keyword-recall metric.
  - We reuse this code unchanged.
- **HippoRAG 2's answering setup (verified in its code)**, needed for the embedding-retrieval baseline:
  - **Prompt:** one template, `rag_qa_musique`, used for every dataset. A system message asks for step-by-step reasoning after "Thought:" and a concise final answer after "Answer:". It includes one worked example (the Neville A. Stanton question).
  - **Passages:** the top 5, each as "Wikipedia Title: ..." followed by the question.
  - **Settings:** temperature 0, up to 2,048 new tokens.
  - **Answer extraction:** the text after "Answer:"; the whole response if "Answer:" is missing.
  - The embedding baseline reproduces this setup exactly (prompt, top 5, temperature, extraction), only with DeepSeek, so it's a faithful copy of the published method. Our agent keeps its own one-line format instruction (§4.7), which asks for the same thing: a short, definitive answer.
- **What is tested:** multi-step fact-finding across passages. Counting and aggregation, arithmetic and timelines are **not** tested. Describe the claim accordingly.
- **Validation and test share a domain** (Wikipedia, multi-step), on purpose. DocFinQA is the only different domain and serves as a guard.

### 5.3 Optional later test sets
| Set | Size | Note |
|---|---|---|
| LongBench version 2 | 503 multiple choice; 8k–1.38M words | Disclose that the version 1 prototype was run on it |
| LV-Eval at original lengths | 623 questions × 5 lengths (16k–256k words) | Accuracy as length grows |
| DocFinQA test split | 922 | Same type as the guard set |
| BrowseComp-Plus, 1,000-document setting | 150 of 830 | Very hard web research |
| OOLONG | — | Would add counting and aggregation |
| MultiHop-RAG | 2,556 | Lowest priority. Its official scorer is too lenient: a fixed hedge scores 43%, and a majority-answer guess scores 53.1%. Strict scoring only |

### 5.4 Training data (phase 2 only)
MuSiQue training split (19,938, **minus the 1,400 used for validation** and anything sharing a sub-question or supporting passage with them) and DocFinQA training split (5,735). Before any training, remove anything overlapping a test item: the same question, a shared 13-word sequence, a near-duplicate, or the same source document.

---

## 6. Comparisons

All use DeepSeek, the same three test sets and the same scorer. Every system uses our format instructions (§4.7), except embedding retrieval, which copies HippoRAG 2's published answering prompt exactly (§5.2).

| # | System | What it shows | When |
|---|---|---|---|
| 1 | **The agent** (full system) | Main result | Test run, week 3 |
| 2 | **RLM-style ablation:** the same harness with only the raw text in a variable plus `llm` sub-calls (no index, notes or checker), and the same caps | How much the search layer, notes and checker add over the RLM approach | Week 3 |
| 3 | **Embedding retrieval:** top 5 passages, DeepSeek answers. Embeddings computed once on a free GPU (NV-Embed-v2 as in HippoRAG 2, or bge-m3, stated) | The standard approach | Week 2, in the background |
| 4 | **No-document run:** DeepSeek answers with no document | Memorization; defines the clean subset | Week 2, in the background |
| 5 | **Full context** | Cost **calculated only** (collection tokens × price); can't run at these sizes | Analysis |

- Published HippoRAG 2 / GraphRAG / RAPTOR / embedding retrieval scores (made with Llama 3.3 70B) go in a separate table labelled **"different model, for reference only"**. No claim rests on them.
- Comparisons 3 and 4 don't depend on the agent, so they can run during tuning. Their test results stay unread until the agent's test run is done.
- **Optional later:** HippoRAG 2's own code run with DeepSeek (needed only to claim "beats HippoRAG 2"), the official RLM code, and more ablations (no notes, no checker, no `llm_map`, adding embedding search).

---

## 7. Metrics and reporting
- **Accuracy (main): judged accuracy** per test set (§7.1). **Secondary:** F1 and exact match. All with 95% bootstrap confidence intervals and paired significance tests. MuSiQue is also broken down by 2, 3 and 4 steps; HotpotQA is also reported on the clean subset.
- **Tokens (a result, not a target):** the median, 90th percentile and maximum per question; main agent and sub-calls separately; tokens used ÷ collection tokens.
- **Cost:** dollars per question at list price on a stated date.
- **Latency:** the median, 90th percentile and maximum, at a stated level of parallelism.
- **Cap hit rate** for each limit (aim for under 1%), with accuracy on the questions that hit it.
- **Evidence:** citation accuracy against MuSiQue's and HotpotQA's gold supporting passages; checker rejections; wrong answers the checker prevented.
- **Stability:** 2–3 runs with different seeds for the agent and the ablation.
- **Tool use:** how often each tool was used, plus an error analysis of 50 failures (from the held-out half, never from the test sets).
- **Main figures:**
  1. accuracy against cost for each test set (agent, ablation, embedding retrieval, full-context cost marker);
  2. the token distribution per system;
  3. accuracy by number of steps on MuSiQue.
- **Optional:** a cap sweep on the tuning half (accuracy at caps of 10k / 20k / 40k / 80k tokens).

### 7.1 Judged accuracy (adopted 2026-11-23, pending the hand-label check)
**Why:** F1 counts shared words, so it marks down correct answers worded differently ("University of Lyon, France") and gives credit to wrong ones ("University of Paris"). F1 and exact match stay as secondary metrics because they are reproducible and comparable with published scores. Published HippoRAG 2 scores can only be compared using F1 or exact match.

**Applies to** MuSiQue, HotpotQA and LV-Eval. DocFinQA keeps its numeric rule (§5.1).

**How an answer is graded** (`src/arepl/eval/judge.py`):
1. Exact match after normalization: correct, no model call.
2. Empty answer, failure or timeout: incorrect, no model call.
3. Otherwise GLM-5.3 Flash, at temperature 0, sees only the question, the accepted answers and the prediction, and returns correct or incorrect. It doesn't see the system's name or the agent's reasoning. An unreadable reply is retried once, then stops the grading run; it is never counted as a wrong answer.

**Safeguards:**
- The same judge grades every system in a comparison. The GLM cross-model run and the DeepSeek run it is compared with are both graded by DeepSeek.
- **Hand-label check:** ~100 validation answers that aren't exact matches, from both the agent and embedding retrieval, plus extra similar-name cases. Labeled without seeing the system or the verdict. Report agreement overall and per system; at least 95% is needed. Otherwise the prompt is revised on a **new** labeled sample, or F1 becomes the main metric again.
- The prompt, model and settings are frozen with the git tag. Every verdict is saved with a fingerprint of them.
- Grading tokens are counted separately from the agent's.
- If judged accuracy and F1 disagree about which system is better, both are reported and the claim is qualified.
- The clean subset uses judged accuracy: questions judged wrong in the no-document run.

**Smoke test (2026-11-23):** 40 made-up cases with labels fixed in advance, three runs each. GLM 39/40 in every run, 0 changed verdicts; DeepSeek 39, 39 and 40, one changed verdict. Both had 0 failed or unreadable replies in 120 calls. GLM's one miss: it accepted "University of Lyon 2" for "University of Lyon". The prompt and cases have the same author, so this is not a measure of accuracy.

**Judge lead to check:** in the pipeline check it accepted "Millbay Marina" for "Millbay Docks" / "Millbay", which is debatable. Include similar-name cases in the hand labels.

**Cost:** about $0.00003 (made-up cases) to $0.00005 (pipeline check) per judgment at list price ($0.12 / $0.40 per million input / output tokens, 2026-11-23).

---

## 8. Integrity and overfitting

**What counts as tuning:** any decision made after seeing results on some data. That includes:
- prompt wording, tools, settings and limits;
- choosing models or versions;
- answer extraction;
- fixing bugs found by reading failures;
- **reading questions or failure logs.**

**Not tuning** (allowed on test sets):
- building indexes;
- checking that data loaded correctly (counts and format, without reading answers);
- fixing crashes, logged as infrastructure fixes;
- running the scorer once at the end.

**Rules:**
1. Test sets are sealed. The code is frozen with a git tag, then run once per system. Every question counts; errors and timeouts score as wrong. Re-runs happen only after logged infrastructure failures.
2. All tuning happens on the tuning half, with quick checks on 100-question subsets.
3. **Change log:** each change records what, why (a general reason, never a specific question), which result prompted it, and whether it helped.
4. A change is kept only if it beats the noise (about ±3–4 points on ~700 questions), or fixes a clear general bug, **and** it helps both MuSiQue and DocFinQA.
5. Keep the number of versions tried small and deliberate.
6. No validation or test questions or answers in the prompt. An automated check fails on any 8-word sequence from any dataset appearing in the prompts or code.
7. The held-out half is scored once, before testing. A large drop from the tuning half means overfitting.
8. Report the gap between validation and test scores.
9. **Memorization:** report results on the clean subset (questions DeepSeek is judged to get wrong with no document, §7.1). Report DeepSeek's training cutoff next to each benchmark's release date. Claims must hold on the clean subset.
10. **Cross-model check:** the final prompt is run unchanged on GLM-5.3 Flash, on the held-out half and optionally on the test sets. DeepSeek judges both sides of this comparison (§7.1).
11. **Disclosure:** the version 1 prototype was run on LongBench version 2 (optional test set only).

---

## 9. Demo (Gradio or Streamlit)

1. **Choose or upload:** preloaded benchmark collections (which can show the correct answer), or uploaded PDF, TXT or DOCX files. Plain-text PDFs only; scanned PDFs are not supported.
2. **Preparation:** text extraction, splitting and indexing with a progress display. No model calls. Saved, so reopening is instant.
3. **Ask:** the steps appear live in plain language, and "show code" reveals the exact Python and its output.
4. **Answer:** a short answer plus the supporting facts, each with a clickable source that opens the passage with the sentence highlighted and its file and page. If the evidence isn't there, it says so.
5. **Cost panel:** tokens (main agent and sub-calls), dollars, time, and the comparison with putting the whole collection in the prompt.
6. **Follow-up questions** reuse the loaded collection.

Differences from the experiments:
- free-form questions with a default "free answer" type (a short answer plus supporting facts);
- no scoring except on preloaded examples;
- a time ceiling of about 2 minutes.

Built after the system is frozen, so it shows exactly what was tested.

**Open questions:**
- Extract tables from uploaded PDFs? This matters for financial documents.
- Should the model choose `k` in `search` (default 10)? Recommended yes.

---

## 10. Deliverables
1. **Public repository:** harness, adapters, scorers, indexes code, logs, and scripts that generate every table and figure.
2. **Short report:** setup, results tables, the figures in §7, integrity measures, the change log and limitations.
3. **Demo** (§9).

---

## 11. Timeline (about 4 weeks, close to full time)

| Week | Work | Done when |
|---|---|---|
| 1 | Data loaders with pinned versions and checksums; the HippoRAG 2 scorer and DocFinQA numeric scorer; the validation split; overlap and contamination checks; indexes; the Python session and tools; the loop, logging, checker and limits; the week 1 checks (§14) | Runs end to end on 20 tuning questions |
| 2 | Calibration run and cap; tuning on the tuning half with the change log. **In the background:** embeddings on a free GPU, embedding retrieval and no-document runs | Agent beats embedding retrieval on the tuning half |
| 3 | Freeze (git tag); held-out check; **test run** on the three test sets; RLM-style ablation; second seed | All test numbers in the logs |
| 4 | Analysis and figures; GLM cross-check; demo; write-up | Report, repository and demo done |

**Speed-ups:**
- fixed 100-question subsets for quick feedback;
- caching every call;
- running independent baselines during tuning;
- capping the number of questions running at once to stay within Particle's rate limits, with retry and backoff.

**Bottleneck:** model throughput. A full test run is about 2,100 questions × 10–20 calls, which takes hours.

---

## 12. Future work: phase 2 (only with university GPU access)
1. Run the frozen agent on the training questions; keep correct, cited runs; fine-tune Qwen3 8B on them with LoRA.
2. Reinforcement learning (GRPO with LoRA). Reward: correct answer, plus citation accuracy, minus a penalty for cost on correct answers, minus a penalty for format or crash errors. Documents lengthen gradually (32k → 2M tokens).
3. A cascade: the small model answers first and hands hard questions to DeepSeek. Then learned delegation: the small model calls the larger model as a tool, and reinforcement learning teaches it when.

The 8B model is the one trained because training a 70B-class model, or any API-only model, is out of reach for one person. The untrained agent's results also show the method works on its own.

---

## 13. Name

"DocREPL" is dropped. Candidates:
- **Sleuth:** investigates and shows its evidence;
- **Spelunk:** explores deep collections;
- **PageScout:** finds the right pages;
- **Ledger:** its record of cited facts;
- **Traverse:** moves fact to fact.

Check GitHub and arXiv for clashes before choosing.

---

## 14. Risks, and checks for week 1

**Risks**
| Risk | Response |
|---|---|
| Doesn't beat embedding retrieval on HotpotQA | Expected to be close; MuSiQue is the headline; report HotpotQA's clean subset |
| The judge makes mistakes, or favors one system | Hand-label check with agreement per system; F1 and exact match reported alongside (§7.1) |
| Particle credit runs out (GLM is listed as paid) | Check the balance before large runs; log cost per run; grade last, with cached verdicts |
| Small LV-Eval sample | Report it with its confidence interval |
| Particle rate limits or outages | Concurrency cap, retry with backoff, caching; record dates and settings |
| DeepSeek has memorized the benchmarks | No-document run; report the clean subset |
| The token cap shapes results | Calibrated from data; hit rate reported; raise it if it triggers often |
| RLM-style ablation matches the agent | Still a finding: report accuracy against cost and stability |
| Time overrun | Drop the second seed, the GLM test run and the demo polish, in that order |

**Week 1 checks**
- [x] Which split the HippoRAG 2 HotpotQA questions came from. *Done 2026-11-23: all 1,000 from the official development split (§5.2).*
- [x] The wording of the HippoRAG 2 answering prompt and scorer details; DocFinQA's scoring rule. *Done 2026-11-23: HippoRAG 2 verified in its code (§5.2). DocFinQA has no official scorer, so we defined our own rule (§5.1).*
- [x] `bm25s` defaults (one-character tokens, common-word list) and its save and load. *Done 2026-11-23 (§4.2).*
- [x] GLM-5.3 Flash available on Particle and usable as a judge. *Done 2026-11-23 (§7.1).*
- [ ] Particle's account limits and **credit balance**; DeepSeek's training cutoff. *Known (2026-11-23): both models are listed `is_free: false`; DeepSeek is $0.25 / $0.03 / $1.00 per million input / cached input / output tokens (reasoning counts as output); a "flex" tier is listed at half price (untested); token counts are returned with each response.*
- [x] Model client and pipeline check. *Done 2026-11-23: 20 tuning questions, no documents. 0 errors, 0 retries, $0.0158 at list price; a rerun came entirely from the cache with identical results. No-document answers averaged 824 tokens, about 730 of them reasoning; the longest used 3,987, close to the 4,000 output limit, so later runs need a higher limit. 8 of 20 judged correct, which is too few questions to be a memorization result.*
- [x] Agent loop, support check and limits. *Done 2026-11-23. First live run: 3 tuning questions (all 2-step), 3 judged correct, 2 submitted, 1 ran out of its 15 steps. Median 49,441 tokens per question, mostly re-sent history (80% of agent input was served from the provider's cache), about $0.0044 per question at list price. Far too few questions to conclude anything. Seen: the agent sometimes searches for guesses from memory, and keeps searching after it already has the answer.*
- [x] Estimate the cost of the full test run from the first 20 agent questions **before** any large run. *Done 2026-11-23: 20 tuning questions (15 two-step, 3 three-step, 2 four-step), $0.0042 per question at list price, so about $9 per pass over the 2,124 test questions if they cost the same. Harder questions and LV-Eval are not measured. 16 judged correct, 14 submitted (12 correct), 6 ran out of steps (4 correct). Tokens: median 27,883, mean 27,607; submitted 9,013, out of steps 51,841. Too few questions to conclude anything about accuracy.*
- [ ] First tuning candidates, from those 20 (apply one at a time, log each): (1) stop searching once evidence is found: in the 16 questions where every gold passage was listed, a median of 6.5 steps followed, and 8 had 8 or more ("listed" means its ID appeared in the output, so this overstates the waste somewhat); (2) replies in DeepSeek's native tool-call format instead of a Python block: 8 of 201 steps, 5 questions; (3) the support check rejected 5 times, none led to a different answer, and 2 rejections hit answers judged correct; (4) an out-of-steps final answer can be a guess from memory instead of "I don't know"; (5) misspelled names ("Ekuran" for "Ekuan") defeat keyword search.
- [x] Changes 1 and 2, rerun on the same 20. *2026-11-23: a general "submit once supported" prompt line, and native tool calls translated to Python (14 of 14 ran). Both together, so effects are not separable. 17 correct (was 16), submitted 15 (was 14), out of steps 5 (was 6), mean tokens 22,657 (was 27,607), median 14,312 (was 27,883), $0.0034 per question. The same questions suggested the changes, so this is not evidence of generalization; confirm on about 200 other tuning questions with the native fix on both sides. Keep rule, fixed beforehand: tokens drop clearly and accuracy falls by no more than 2 points. No further termination tuning after that.*
- [x] Support check made fact by fact. *2026-11-23: the checker lists each needed fact with a word-for-word quote; code accepts only quotes found in the cited passage; any fact without one rejects. This replaces the earlier single yes/no and its "obvious steps" exception (spelling, simple arithmetic, and which country or continent a place is in are still exempt). Replayed on 31 distinct logged submissions: it catches both known uncited-fact cases (Wizard of Oz, Moscow snow); passes 12 of 15 that cite every gold passage (was 13) and 5 of 16 that don't (was 9). Known limits: it can leave a link out of its list (Rhode Island), and is strict on common knowledge (Moscow is Russia's capital). Run inside the agent next.*
- [x] Fact-by-fact check and final-answer check, rerun on the same 20. *2026-11-23: 17 correct (unchanged, same answers), 12 submitted (was 15), 8 out of steps (was 5), mean tokens 27,375 (was 22,658), $0.0054 per question at list price (was $0.0034), about $11.50 per test pass. 7 submissions were rejected: 2 were repaired (one by finding the missing Wizard of Oz passage), 5 never passed and used every step. 14 marked passed, one of them an "I don't know", which skips the support check: report it separately.*
- [x] Two simple systems on the same 20 (`scripts/run_simple.py`). *2026-11-23: memory 7 correct, 852 tokens, $0.0008 per question; top 10 keyword results in one call 13 correct, 5 correct and supported, 1,736 tokens, $0.0008; agent 17 correct, 12 correct and supported, 27,375 tokens, $0.0054. On the 13 questions memory got wrong: retrieval 6, agent 10. The agent was tuned while looking at these 20 and the simple systems were not, so the comparison favors the agent; repeat on unseen tuning questions. Keyword retrieval is not the embedding baseline.*
- [x] Version B and the two simple systems on 200 tuning questions not used before (91 two-step, 78 three-step, 31 four-step; `--fresh`). *2026-11-23. Judged correct: memory 108, keyword retrieval 133, agent 146. Agent minus retrieval +6.5 points, 95% bootstrap interval 0.5 to 12.5 (treats questions as independent; many share the same final fact, so the true interval is wider). Agent right and retrieval wrong 26, the reverse 13. By steps (memory / retrieval / agent): two 48/67/69, three 38/43/53, four 22/23/24. On the 92 that memory got wrong: 31 / 47 (retrieval / agent). Exact match 74 / 100 / 105. Correct and supported: retrieval 25, agent 101 (the agent can retry after a rejection, retrieval cannot). Agent: 115 submitted (101 correct), 85 out of steps (45 correct, 70% of tokens), mean 34,110 tokens, $0.0071 per question; retrieval 1,863 tokens, $0.0009. 35% of tokens come after step 10, but 26 submissions (22 correct) also came after step 10, so a limit of 10 would cost submissions. 100 questions had a rejection; 21 of them ended supported. Support check is 35% of cost. Judge looks lenient on a few (for example 1720 for mid-18th century); hand-label check still pending.*
- [ ] Embedding retrieval, **not run** (replaced by IRCoT with BM25, §16). *Built 2026-11-23, waiting for vectors: `src/arepl/index/dense.py`, `src/arepl/baselines/`, `notebooks/embed_nvembed.py` (Kaggle, two T4 GPUs, not yet run), `scripts/export_for_embedding.py`, `scripts/run_embedding.py`. Model NV-Embed-v2 (license CC BY-NC 4.0, research use), pinned revision, instruction and 2,048 length from HippoRAG's code; float16 (HippoRAG: auto). HippoRAG's answering prompt is vendored unchanged (MIT, commit d5c8329). One difference: 8,000 output tokens instead of 2,048, because DeepSeek's reasoning counts toward it. Particle lists no embedding model.*
- [x] Change 3: prompt asks for several independent lookups per block, with a loop as its example. *Made 2026-11-23 (prompt only). *Run on the same 200, 2026-11-23: 150 correct (was 146; interval of the difference -1.5 to +5.5 points), 108 correct and supported (101; -1 to +8), 66 out of steps (85), submitted 134 of which 112 correct (115, 101), all gold passages listed 177 (163), citation recall 0.81 (0.76), mean tokens 49,383 (34,110), $0.0099 per question ($0.0071). Steps with more than one lookup 1,237 of 2,000 (51 of 2,156); output per step 3,197 characters (1,013), cut off at 3,000 in 932 steps. By the rule fixed beforehand (clear gain in accuracy or support, or clear token drop) it is not kept as it stands. Decision pending*. The step limit stays at 15; the 10-step comparison is dropped at the user's request. Baseline to compare with: the 200-question version B run (146 correct, 101 supported, 85 out of steps, 34,110 tokens).*
- [x] Change 4 (on top of change 3): `read()` result works like text and like a passage; re, json and math pre-loaded; `show()` prints a 400-character excerpt chosen by the search words and does not repeat parts already seen. *Same 200, 2026-11-23 (already used for tuning, so not evidence of generalization): 154 correct (change 3: 150, interval of the difference -2 to +6 points; version B: 146, 0 to +8), 115 correct and supported (108, -1 to +8; version B 101, +2.5 to +12), exact match 117 (108), F1 0.694, 55 out of steps (66), all gold passages listed 175 (170), mean tokens 44,245 (49,383, interval -8,148 to -2,171; version B 34,110), $0.0088 per question ($0.0099; version B $0.0071). Earlier steps listed all gold: 177 counted the uncut output; 170 and 175 here count what the model saw. 57 steps failed, almost all from passage IDs written without quotes; fixed afterwards (IDs are now defined names), not rerun.*
- [x] Change 5 (rejections list matching passages already found; one evidence rejection instead of two; the rejected answer is kept when steps run out), tried and **not kept**. *Same 200, 2026-11-23, with the unquoted-ID fix: 153 correct (change 4: 154), 108 correct and supported (115; difference -3.5 points, interval -7 to -0.5), 37 out of steps (55), mean tokens 39,513 (44,245), $0.0080 (0.0088). The rule fixed beforehand needed the supported count not to clearly fall, so it was reverted. The three parts and the unquoted-ID fix ran together and were not tested separately. Diff: logs/rejection_changes_not_kept.patch.*
- [x] Lower reasoning effort in the support check, replayed on 100 logged submissions, **not adopted**. *"low": same decision 93/100, 889 reasoning tokens per check; "none": 79/100; the current setting asked again: 91/100, 1,381 tokens. The 95% bar set beforehand was above the check's own consistency, so "low" is not distinguishable from noise.*
- [x] **Agent frozen 2026-11-23**: change 4 plus the unquoted-ID fix. This exact combination has not been run on 200 questions yet. Only crash fixes from here.
- [x] **Confirmation on 200 untouched tuning questions** (frozen agent, `--fresh --skip 200`; no overlap with any earlier run; 110 two-step, 49 three-step, 41 four-step), 2026-12-03. Judged correct: agent 147, keyword retrieval 122, memory 86. Agent minus retrieval +12.5 points (95% bootstrap interval 7 to 18.5); agent right and retrieval wrong 31, the reverse 6. Correct and supported: agent 107, retrieval 33 (+37 points, 30.5 to 44). Exact match 112 / 94 / 57; F1 0.679 / 0.584 / 0.406. By steps (memory / retrieval / agent): two 46/75/83 of 110, three 24/31/38 of 49, four 16/16/26 of 41. Agent: 134 submitted, 66 out of steps, mean 45,896 tokens (median 35,165), $0.0092 per question; retrieval 2,027 tokens, $0.0011; memory $0.0007. Answers that passed the citation check: 107 of 132 correct (81%); the rest: 40 of 68 (59%). Four retrieval questions first stopped at the run's cost limit and were finished from the cache in a second run. Spent $2.36.
- [ ] (dropped: the 10-step version C) 200-question comparison (tuning questions, these 20 left out): A no stopping line, 15 steps; B stopping line, 15; C stopping line, 10. Rule fixed beforehand: keep a change if tokens drop clearly and accuracy and citation recall each fall by no more than 2 points; for C, 3- and 4-step questions must not clearly get worse. Also report the supported share. No termination tuning after this.
- [ ] Some gold answers look ambiguous or wrong (seen: a question with several valid counties, a Mustang prototype year, a person's birthplace not stated in any gold passage). Report scores as they are; do not edit gold answers.
- [x] Judge hand-label check. *Done: 116 judge decisions labelled without the system shown; agreement 109 of 116 (94%), below the 95% bar set in §7.1 by one decision. Wrongly accepted: agent 3 of 35, retrieval 2 of 28, memory 2 of 29, so the leniency is about equal across systems. Kept as the main measure, with exact match and F1 reported alongside.*
- [ ] Literature search for RLM + retrieval / citation work; read the NeurIPS 2026 critique in full.
- [ ] Whether the official RLM code can be pointed at Particle (only if the official RLM is wanted later).

---

## 15. Key references
- **Benchmarks:**
  - LongBench v2 (2412.15204)
  - LV-Eval (2402.05136)
  - HippoRAG 2 (2502.14802; data osunlp/HippoRAG_2)
  - BrowseComp-Plus (2508.06600)
  - DocFinQA (2401.06915)
  - MuSiQue (2108.00573)
  - MultiHop-RAG (2401.15391)
  - NoLiMa (2502.05167)
  - OOLONG (2511.02817)
  - RULER (2404.06654)
  - Lost in the Middle (2307.03172)
- **Retrieval methods:**
  - RAG (2005.11401)
  - IRCoT (2212.10509)
  - FlashRAG (2405.13576)
  - RAPTOR (2401.18059)
  - GraphRAG (2404.16130)
  - Is Grep All You Need? (2605.15184)
- **Recursive Language Models and code agents:**
  - Recursive Language Models (2512.24601; code alexzhang13/rlm)
  - RLM reproduction (2603.02615)
  - When Are Recursive Language Models Useful? (NeurIPS 2026; OpenReview EP6juBg2Vz)
  - Prime Agent (2608.23552)
  - Context as an Environment (2608.21690)
  - LangChain: How to Use RLMs in Deep Agents (blog, 2026)
  - CodeAct (2402.01030)
- **Reinforcement learning (phase 2):**
  - Search-R1 (2503.09516)
  - QwenLong-L1 (2505.17667)
  - MemAgent (2507.02259)

---

## 16. Results and departures from the plan (2026-12-06)

All test numbers below are from one run per system, recorded in `logs/once_runs.json`. Every system used
DeepSeek V4.1 Flash, the same BM25 index and the same grading. Intervals are paired 95% bootstrap intervals;
p-values are exact two-sided McNemar tests.

### 16.1 Results

| Set | Agent | IRCoT | Retrieval | Memory | Agent minus best other system |
|---|---|---|---|---|---|
| MuSiQue test (1,000) | 74.5% | 66.0% | 56.2% | 44.2% | +8.5 over IRCoT (5.8 to 11.2), p = 1e-9 |
| MuSiQue test, clean subset (558) | 59.7% | 48.2% | 31.2% | — | +11.5 over IRCoT (7.3 to 15.6) |
| HotpotQA test (1,000) | 91.5% | — | 87.8% | 70.8% | +3.7 (2.1 to 5.3), p = 1e-5 |
| HotpotQA test, clean subset (292) | 75.0% | — | 66.1% | — | +8.9 (4.1 to 13.7) |
| LV-Eval test (124) | 13.7% | — | 12.1% | 4.0% | +1.6 (−2.4 to 5.6), p = 0.69, no difference |
| MuSiQue held-out validation (700) | 75.0% | — | 56.6% | 43.3% | +18.4 (14.9 to 22.0) |
| DocFinQA test (922), version 1 | 58.9% | — | 58.5% | 2.8% | +0.4 (−1.7 to 2.6), p = 0.77, no difference |
| DocFinQA test (922), version 2 | 62.1% | — | 58.5% | 2.8% | +3.7 (1.5 to 5.9); +3.3 over version 1 (1.4 to 5.1) |

- **Citations (MuSiQue test):** correct and supported answers: agent 547, IRCoT 326, retrieval 137. Citation recall /
  precision against the gold passages: 0.79 / 0.84, 0.61 / 0.78, 0.46 / 0.75.
- **By number of steps (MuSiQue test, retrieval / IRCoT / agent):** two-step 328 / 382 / 405 of 518; three-step
  175 / 203 / 244 of 316; four-step 59 / 75 / 96 of 166.
- **Cost per question at list price:** agent $0.0092 on MuSiQue, IRCoT $0.0031, retrieval $0.0011.
- **Overfitting check:** 73.5% on 200 untouched tuning questions after freezing, 75.0% on the held-out half, 74.5% on
  the MuSiQue test. No sign of overfitting to the tuning half.
- **Goal 1 (§1)** is met against BM25 retrieval and IRCoT, not against embedding retrieval, which was not run.
  **Goal 3** is met in part: every submitted answer must pass the citation check, but an answer given when the agent runs out of steps (322 of 1,000 on MuSiQue) is graded without passing it; correct and supported answers are reported separately. **Goal 2** (token savings against full context)
  was not measured as a figure. **Goal 4** holds for version 1; version 2 is a separate prompt for number questions.

### 16.2 Departures from the plan

1. **Embedding retrieval (§6, comparison 3) was not run.** IRCoT (Trivedi and others, 2023) with BM25 was run
   instead, as the stronger same-model multi-step baseline: 5 passages per step, at most 15 passages and 8
   reasoning sentences, then the retrieval answer prompt. Implementation: `scripts/run_ircot.py`.
2. **The RLM-style ablation, the second seed and the GLM cross-model check (§6, §7, §8 rule 10) were not run.**
3. **The DocFinQA guard rule (§8 rule 4) was not applied while tuning version 1**, which was tuned on MuSiQue
   only. DocFinQA was first run after the MuSiQue test: version 1 matched retrieval on 50 validation questions.
4. **Version 2 for number questions.** An audit of version 1's wrong DocFinQA validation answers found that it
   searched for the question's wording instead of the table items and ran out of steps. Version 2 adds a short
   general guide for number questions (no list of term definitions) and a reminder at half the step limit; the step
   limit stays at 15. Tuned on DocFinQA validation questions 51 to 100, confirmed on 101 to 300 (115 against 105
   correct, +5.0, 1.5 to 9.0, p = 0.021), then run once on the test split. Version 1 remains the frozen agent and
   the default; version 2 was not run on MuSiQue.
5. **The DocFinQA test split (§5.3, optional) was added** as a sealed set after the three main tests. One generic
   question text appears in both DocFinQA splits, about different reports with different answers; the leak check now
   compares question text with the gold answer and reports this case as a note.
6. **Judge agreement was 94%,** one decision below the 95% bar in §7.1. The judge was kept because its leniency
   is about equal across systems and exact match and F1 give the same ordering on MuSiQue and HotpotQA.
7. **Interrupted runs.** A network outage stopped the held-out agent run and one retrieval run hit its spending cap;
   both were finished by replaying saved responses. A partial held-out score and a few held-out question texts were
   seen on the console; the agent was not changed afterwards.
8. **The demo (§9) and a name (§13) are not done.**
