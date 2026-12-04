"""Write the texts to embed, to be uploaded to a PRIVATE Kaggle dataset.

    .venv/Scripts/python scripts/export_for_embedding.py

Only the tuning set. No gold answers or gold passages are written. The held-out half and the
test sets are exported later, when they are needed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arepl.data import DATA_DIR, load  # noqa: E402
from arepl.index.dense import export_rows  # noqa: E402


def main() -> None:
    colls, qs = load("musique_val_tune")
    (name, passages), = colls.items()
    out = DATA_DIR / "embeddings" / f"{name}_tune_texts.jsonl"
    out.parent.mkdir(exist_ok=True)
    rows = export_rows(passages, qs)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(passages)} passages and {len(qs)} questions, {out.stat().st_size / 1e6:.1f} MB: {out}")


if __name__ == "__main__":
    main()
