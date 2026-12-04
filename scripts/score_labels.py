"""Compare your hand labels with the judge, after filling in the sheet from make_label_sheet.py.

    .venv/Scripts/python scripts/score_labels.py

A label counts if it starts with c (correct) or w (wrong); anything else is skipped and listed.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "logs" / "judge_labels"


def main() -> None:
    with open(DIR / "judge_check_sheet.csv", encoding="utf-8-sig", newline="") as f:
        labels = {r["row"]: r["your label (correct / wrong)"].strip().lower() for r in csv.DictReader(f)}
    with open(DIR / "judge_check_key.csv", encoding="utf-8", newline="") as f:
        key = list(csv.DictReader(f))
    skipped = [k["row"] for k in key if not labels.get(k["row"], "")[:1] in ("c", "w")]
    rows = [(k["system"], k["judge"] == "correct", labels[k["row"]][:1] == "c") for k in key if k["row"] not in skipped]
    if skipped:
        print(f"skipped {len(skipped)} rows without a label: {', '.join(skipped[:20])}{' ...' if len(skipped) > 20 else ''}")
    if not rows:
        return
    print(f"labelled {len(rows)}: you and the judge agree on {sum(j == h for _, j, h in rows)}")
    for s in sorted({s for s, _, _ in rows}):
        c = Counter((j, h) for x, j, h in rows if x == s)
        print(f"  {s:9s} judge accepted: you agreed {c[True, True]}, disagreed {c[True, False]}   "
              f"judge rejected: you agreed {c[False, False]}, disagreed {c[False, True]}")
    print("Accepted rows are every judge-only acceptance in the run, so 'disagreed' there is the exact number of\n"
          "answers the judge wrongly counted as correct. Rejected rows are a sample, so treat those as an estimate.")


if __name__ == "__main__":
    main()
