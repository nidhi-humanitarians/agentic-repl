"""Build every validation and test set into data/, then run the cross-set checks.

    .venv/Scripts/python scripts/build_data.py            # all datasets
    .venv/Scripts/python scripts/build_data.py musique_test

These checks only count things and compare IDs and text; no one reads questions or
answers, so running them on the test sets is not tuning.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arepl.data import DATA_DIR, TEST, VALIDATION, docfinqa, hipporag, musique_val  # noqa: E402
from arepl.data.schema import read_questions, save_passages, save_questions, save_report  # noqa: E402


def build_one(name: str) -> None:
    print(f"\n== {name}", flush=True)
    if name in hipporag.LOADERS:
        passages, questions, report = hipporag.build(name)
        save_passages(DATA_DIR / name, passages)
        save_questions(DATA_DIR / name, questions)
        save_report(DATA_DIR / name, report)
    elif name.startswith("musique_val"):
        passages, halves, report = musique_val.build()
        save_passages(DATA_DIR / "musique_val", passages)
        save_report(DATA_DIR / "musique_val", report)
        for qname, qs in halves.items():
            save_questions(DATA_DIR / qname, qs)
            save_report(DATA_DIR / qname, {"dataset": qname, "questions": len(qs),
                                           "collection": "musique_val",
                                           "see": "data/musique_val/report.json"})
    elif name == "docfinqa_val":
        passages, questions, report = docfinqa.build()
        save_passages(DATA_DIR / name, passages)
        save_questions(DATA_DIR / name, questions)
        save_report(DATA_DIR / name, report)
    else:
        raise KeyError(name)
    shown = report if not name.startswith("musique_val") else report
    print(json.dumps({k: v for k, v in shown.items() if k != "answers_not_found_ids"}, indent=2))


def cross_checks() -> dict:
    """No validation question may appear in any test set, by ID or by question text."""
    def ids_and_text(names):
        ids, text = set(), set()
        for n in names:
            if (DATA_DIR / n / "questions.jsonl").exists():
                for q in read_questions(DATA_DIR / n):
                    ids.add(q.id)
                    text.add(" ".join(q.question.lower().split()))
        return ids, text
    vi, vt = ids_and_text(VALIDATION)
    ti, tt = ids_and_text(TEST)
    result = {"validation_test_shared_ids": len(vi & ti),
              "validation_test_shared_question_text": len(vt & tt)}
    save_report(DATA_DIR / "_cross_checks", result)
    return result


def main(argv: list[str]) -> int:
    names = argv or ["musique_test", "hotpotqa_test", "lveval_test", "musique_val", "docfinqa_val"]
    for n in names:
        build_one(n)
    result = cross_checks()
    print("\n== cross-set checks\n" + json.dumps(result, indent=2))
    return 1 if any(result.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
