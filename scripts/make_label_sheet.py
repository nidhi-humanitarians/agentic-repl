"""Build a sheet for checking the answer judge by hand, from one tuning run of all three systems.

    .venv/Scripts/python scripts/make_label_sheet.py logs/agent_..._skip200_... logs/simple_..._skip200_...

Rows: every answer the judge accepted although it did not match a gold answer exactly (where a
lenient judge would show), plus a few the judge rejected, chosen at random (where a strict one
would). The rows are shuffled and do not say which system answered or what the judge decided;
that is in a separate key file, for scoring afterwards with scripts/score_labels.py.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REJECTED_PER_SYSTEM = 8
OUT = ROOT / "logs" / "judge_labels"


def main() -> None:
    rows = []
    for run in map(Path, sys.argv[1:]):
        for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("method") == "judge":
                rows.append({"system": r.get("system", "agent"), "id": r["id"], "question": r["question"],
                             "gold": r["gold"], "answer": r["answer"], "judge": bool(r["correct"])})
    rnd = random.Random(20261204)
    picked = [r for r in rows if r["judge"]]
    for s in sorted({r["system"] for r in rows}):
        rejected = [r for r in rows if r["system"] == s and not r["judge"]]
        picked += rnd.sample(rejected, min(REJECTED_PER_SYSTEM, len(rejected)))
    rnd.shuffle(picked)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "judge_check_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "question", "accepted answers", "answer to label", "your label (correct / wrong)", "note"])
        for n, r in enumerate(picked, 1):
            w.writerow([n, r["question"], " | ".join(r["gold"]), r["answer"], "", ""])
    with open(OUT / "judge_check_key.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "system", "id", "judge"])
        for n, r in enumerate(picked, 1):
            w.writerow([n, r["system"], r["id"], "correct" if r["judge"] else "wrong"])
    acc = sum(r["judge"] for r in picked)
    print(f"{len(picked)} rows ({acc} accepted by the judge, {len(picked) - acc} rejected) -> {OUT / 'judge_check_sheet.csv'}")
    for s in sorted({r["system"] for r in picked}):
        print(f"  {s}: {sum(r['system'] == s and r['judge'] for r in picked)} accepted, "
              f"{sum(r['system'] == s and not r['judge'] for r in picked)} rejected")


if __name__ == "__main__":
    main()
