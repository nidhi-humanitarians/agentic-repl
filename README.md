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
