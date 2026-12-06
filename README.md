# agentic-repl-v2 (working name)

A code-REPL agent for multi-step question answering over very large document collections.
The full plan is in [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

Version 1 of this project is in `../agentic_search_pi` and is kept for reference only.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

## Data

```bash
.venv/Scripts/python scripts/build_data.py     # downloads pinned files, builds data/, runs checks
.venv/Scripts/python -m pytest -q tests
```

Raw files are pinned to fixed Hugging Face commits (`src/arepl/data/sources.py`) and verified
against `sources.lock.json`. Built datasets go to `data/` (not in git). Use them with:

```python
from arepl.data import load
collections, questions = load("musique_val_tune")
```

## Model calls

Copy `.env.example` to `.env` and add your key. Every call goes through `src/arepl/llm/client.py`
(token counts, retries, cache, a dollar limit per run).

```bash
.venv/Scripts/python scripts/pipeline_check.py   # 20 tuning questions, no documents; stops at $0.05
```

## Datasets

| Dataset | Role | Questions |
|---|---|---|
| `musique_val_tune` | validation (tuning) | 700 |
| `musique_val_heldout` | validation (overfitting check, used once) | 700 |
| `docfinqa_val` | validation (finance guard) | 780 |
| `musique_test` | test (headline) | 1,000 |
| `hotpotqa_test` | test | 1,000 |
| `lveval_test` | test | 124 |
| `docfinqa_test` | test (finance, added after the main tests) | 922 |

## What the system does

One model (DeepSeek V4.1 Flash, `deepseek-ai/deepseek-v41-flash-1017`, through the Particle router) answers each
question by writing Python in a persistent session. The session has tools to search the collection (BM25 keyword
search and a name index), read passages, and submit an answer with the IDs of the passages that support it. Before
an answer is accepted, a citation check confirms that each cited passage contains a quote supporting the facts the
answer relies on. The agent has at most 15 steps per question.

Every comparison system uses the same model, the same keyword index, the same answer format and the same grading,
so only the architecture differs:

| System | How it answers |
|---|---|
| Memory | No documents; the model answers from what it knows. Measures how much can be guessed. |
| Retrieval | The top 10 BM25 passages for the question, one model call. |
| IRCoT (Trivedi and others, 2023) | Retrieve 5 passages, write one sentence of reasoning, retrieve 5 more with that sentence, and repeat (at most 8 sentences and 15 passages). Then the retrieval system's answer prompt over the collected passages. |
| Agent | The Python session described above. |

## Grading

- **Correct (main measure):** an exact match after normalization counts as correct with no model call. Otherwise a
  separate judge model (GLM-5.3 Flash, temperature 0) sees only the question, the accepted answers and the
  prediction. On DocFinQA the judge is not used: a number is correct within 1%, or when it equals the gold answer
  after rounding to the gold answer's decimal places (a percentage and a fraction may differ by a factor of 100).
- **Exact match and F1:** the MRQA-style scorer used by HippoRAG 2, reused unchanged, so F1 is comparable with
  published scores.
- **Correct and supported:** correct, and the citation check passed for that answer.
- **Judge check:** 116 judge decisions were hand-labelled without seeing which system produced the answer. The
  judge agreed on 109 (94%). It wrongly accepted 3 agent answers, 2 retrieval answers and 2 memory answers, so its
  leniency is about equal across systems.
- **Statistics:** paired 95% bootstrap intervals (10,000 resamples, seed 0) and the exact two-sided McNemar test.
- **Test sets are sealed:** the code was frozen, each system ran once on every question, and every run is recorded
  in `logs/once_runs.json`; a second run is refused.

## Results

### MuSiQue (1,000 questions, 2 to 4 steps, the headline test)

| | Agent | IRCoT | Retrieval | Memory |
|---|---|---|---|---|
| Correct | **745 (74.5%)** | 660 (66.0%) | 562 (56.2%) | 442 (44.2%) |
| Exact match | 566 | 491 | 415 | 304 |
| F1 | 0.683 | 0.609 | 0.527 | 0.411 |
| Correct and supported | **547** | 326 | 137 | — |
| Citation recall / precision | 0.79 / 0.84 | 0.61 / 0.78 | 0.46 / 0.75 | — |
| Cost per question (list price) | $0.0092 | $0.0031 | $0.0011 | $0.0009 |

- Agent minus IRCoT: **+8.5 points (5.8 to 11.2), p = 1e-9.** Agent minus retrieval: +18.3 (15.3 to 21.3).
  IRCoT minus retrieval: +9.8 (7.2 to 12.4).
- Correct by number of steps (retrieval / IRCoT / agent): two-step 328 / 382 / 405 of 518; three-step 175 / 203 / 244
  of 316; four-step 59 / 75 / 96 of 166. The agent's lead grows with the number of steps.
- **Clean subset** (the 558 questions memory gets wrong, so the answer cannot come from what the model already
  knows): agent 59.7%, IRCoT 48.2%, retrieval 31.2%. Agent minus IRCoT +11.5 (7.3 to 15.6).
- For context only, since the model differs: published F1 on this collection is 48.6 for HippoRAG 2 and 63.0 for the
  best result found (SupportChain, Qwen3.5-9B). Our own single-pass retrieval already reaches 52.7, so much of the
  absolute level comes from the model, not the architecture. The architecture claim rests on the same-model
  comparisons above.

### HotpotQA (1,000 questions)

| | Agent | Retrieval | Memory |
|---|---|---|---|
| Correct | 915 (91.5%) | 878 (87.8%) | 708 (70.8%) |
| Exact match / F1 | 681 / 0.810 | 635 / 0.770 | 489 / 0.615 |
| Correct and supported | 873 | 643 | — |

- Agent minus retrieval: +3.7 (2.1 to 5.3), p = 1e-5. On the clean subset (292 questions): agent 75.0%, retrieval
  66.1%, +8.9 (4.1 to 13.7). Many HotpotQA questions can be answered from one passage, and memory alone gets 70.8%,
  so the clean subset is the more informative number.

### LV-Eval (124 questions, the largest collection)

Agent 17, retrieval 15, memory 5. Agent minus retrieval +1.6 (−2.4 to 5.6), p = 0.69: **no measurable difference.**
Every system does badly. The set is small, uses deliberately misleading look-alike facts and replaced words, and
13 of its gold answers do not appear word for word in the collection.

### MuSiQue held-out validation (700 questions, an overfitting check)

Run once, after freezing and before any test set. Agent 525 (75.0%), retrieval 396 (56.6%), memory 303 (43.3%).
On 200 untouched tuning questions run just after freezing, the agent scored 73.5%, so there is no drop on the
held-out half, and the held-out and test scores (75.0% and 74.5%) agree.

### DocFinQA (financial annual reports, numeric answers)

| | Version 2 | Version 1 | Retrieval | Memory |
|---|---|---|---|---|
| Correct, test (922 questions) | **573 (62.1%)** | 543 (58.9%) | 539 (58.5%) | 26 (2.8%) |
| Ran out of steps | 105 | 141 | — | — |
| Cost per question | $0.0056 | $0.0062 | $0.0016 | $0.0026 |

- **Version 1 (the frozen agent) does not beat retrieval on financial reports:** +0.4 (−1.7 to 2.6), p = 0.77.
- An audit of version 1's wrong answers on 50 validation questions found that it often searched for the question's
  own wording ("range", "change") instead of the table items, and ran out of steps. **Version 2** adds a short,
  general guide for number questions (no list of term definitions) and a reminder at half the step limit to compute
  and submit. It applies only to number questions and does not change the step limit. It was tuned on validation
  questions 51 to 100, confirmed on questions 101 to 300 (+5.0, 1.5 to 9.0), and then run once on the test split.
- Test: version 2 minus version 1 **+3.3 (1.4 to 5.1), p = 0.0008**; version 2 minus retrieval +3.7 (1.5 to 5.9).
- About a third of test questions (303) are wrong for every system. FinQA questions were written for a single table,
  so over a whole report many are ambiguous, and some gold answers are doubtful.

## Limitations

- **One model and one retriever.** Every system uses DeepSeek V4.1 Flash and BM25. No dense-embedding retrieval was
  run, so the absolute numbers are not comparable with published systems; only the same-model comparisons are.
- **The judge is slightly lenient** (94% agreement with hand labels). The leniency is about equal across systems,
  and exact match and F1, which use no judge, show the same ordering on MuSiQue and HotpotQA.
- **LV-Eval shows no gain,** and its 124 questions give intervals of about ±8 points.
- **The agent runs out of steps often** on MuSiQue (322 of 1,000). Its answer is then graded as given.
- **Interrupted runs.** A network outage stopped the held-out agent run and one retrieval run hit its spending cap.
  Both were finished by replaying the saved model responses (temperature 0, cached by full request), which gives
  identical results. While the first held-out run was stopping, a partial score and a few held-out question texts
  were printed to the console and seen; the agent was not changed afterwards.
- **The citation check sets no minimum quote length,** so a very short quote can pass.
- **The DocFinQA guard rule was not applied.** The plan said a change is kept only if it helps both MuSiQue and
  DocFinQA. Version 1 was tuned on MuSiQue alone; version 2 was tuned on DocFinQA alone, is a dataset-motivated
  prompt, and is a separate opt-in version (`--version 2`) that was not run on MuSiQue.
- **The DocFinQA test split was added after the main tests,** as an optional set from the plan. One generic
  question text appears in both the DocFinQA validation and test splits, about different reports with different
  answers; the validation question was never used.
- **Cost** is list price at the Particle standard tier, read on the date recorded in `src/arepl/llm/client.py`.

## Demo

```bash
.venv/Scripts/streamlit run scripts/demo_app.py      # then open http://localhost:8501
```

Watch the frozen agent answer a question step by step, with each step described in plain words and the
cited sources shown with the confirmed evidence highlighted. Example questions are validation questions
already run, so they replay from the saved responses (instant and free; this needs the original `cache/`
folder). A typed question is answered live over the MuSiQue tuning collection, at about one cent each.
The page accepts connections from this computer only (`.streamlit/config.toml`).

## Reproducing the runs

```bash
.venv/Scripts/python scripts/run_agent.py  --dataset musique_test --once --max-usd 15
.venv/Scripts/python scripts/run_ircot.py  --dataset musique_test --once --max-usd 8
.venv/Scripts/python scripts/run_simple.py --dataset musique_test --once --max-usd 5
.venv/Scripts/python scripts/run_agent.py  --dataset docfinqa_test --once --version 2 --max-usd 10
```

Model calls are cached by full request, so with the original `cache/` folder these replay at no cost. Without it,
the runs call the model again; at temperature 0 the results should be close but are not guaranteed identical.
