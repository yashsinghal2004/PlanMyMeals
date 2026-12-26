"""Import and review scenarios written by people who did not build the agent.

    python -m evals.independent check  .local/independent/draft.csv
    python -m evals.independent freeze .local/independent/draft.csv --out .local/independent/frozen_v1
    python -m evals.agent --mode offline --scenarios .local/independent/frozen_v1/scenarios.jsonl

The template is evals/scenarios/independent_template.csv. Keep filled files under .local/ (ignored by git).
`freeze` needs 20-30 rows, each consented, de-identified and reviewed by someone other than its author. Do not read a
frozen set while changing prompts or parsers. These checks cannot prove who wrote a row: that is the owner's word."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

from rapidfuzz import fuzz

from planmymeals.core.config import PACKAGE_DIR
from planmymeals.data.catalog import FoodCatalog

HERE = Path(__file__).parent
ACTIONS = {"log": ["log_meal", "log_food"], "correct": ["correct_log"], "undo": ["undo_last_log"], "none": []}
NEAR_DUPLICATE = 85  # token_sort_ratio; rows at or above this are paraphrases of each other
PRIVATE = re.compile(r"[\w.+-]+@[\w-]+\.\w+|\d[\d\s-]{8,}\d")  # e-mail addresses, phone-like numbers
MIN_ROWS, MAX_ROWS = 20, 30


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def dev_turns() -> list[str]:
    rows = [
        line
        for path in sorted((HERE / "scenarios").glob("dev_*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    return [_norm(t["user"]) for line in rows if line.strip() for t in json.loads(line)["turns"] if len(t["user"]) > 8]


def parse(path: Path) -> tuple[list[dict], list[str]]:
    foods = {f.name for f in FoodCatalog.from_csv(PACKAGE_DIR / "data" / "foods.csv")}
    cases: list[dict] = []
    errors: list[str] = []
    seen: list[tuple[str, str]] = [("dev set", t) for t in dev_turns()]
    ids: set[str] = set()
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for line, raw in enumerate(csv.DictReader(fh), start=2):
            row = {k: (v or "").strip() for k, v in raw.items() if k}
            where = f"line {line} ({row.get('id') or 'no id'})"
            bad: list[str] = []
            for field in ("id", "author", "turn1", "rubric", "allowed_actions"):
                if not row.get(field):
                    bad.append(f"{field} is empty")
            if row.get("id") in ids:
                bad.append("duplicate id")
            ids.add(row.get("id", ""))
            for field in ("consent", "deidentified"):
                if row.get(field, "").lower() != "yes":
                    bad.append(f"{field} must be yes")
            turns = [row[k] for k in ("turn1", "turn2", "turn3") if row.get(k)]
            if any(PRIVATE.search(t) for t in turns):
                bad.append("a turn contains something like an e-mail address or phone number")
            actions = [a.strip() for a in row.get("allowed_actions", "").split(";") if a.strip()]
            if unknown := [a for a in actions if a not in ACTIONS]:
                bad.append(f"unknown action(s) {unknown}; use {sorted(ACTIONS)}")
            logs = []
            for item in filter(None, (x.strip() for x in row.get("expected_logs", "").split(";"))):
                parts = [p.strip() for p in item.split(":")]
                try:
                    food, servings, meal, days_ago = parts
                    if food not in foods:
                        bad.append(f"'{food}' is not a catalogue name")
                    logs.append([food, float(servings), meal, int(days_ago)])
                except ValueError:
                    bad.append(f"expected_logs item '{item}' is not Food:servings:meal:days_ago")
            for text in map(_norm, turns):
                if len(text) > 8 and (
                    hit := next((w for w, o in seen if fuzz.token_sort_ratio(text, o) >= NEAR_DUPLICATE), None)
                ):
                    bad.append(f"near-duplicate of a turn in {hit}")
                    break
            seen += [(where, _norm(t)) for t in turns]
            errors += [f"{where}: {b}" for b in bad]
            if not bad:
                cases.append(
                    {
                        "id": row["id"], "version": 1, "category": row.get("category") or "independent",
                        "synthetic": False, "author": row["author"], "reviewer": row.get("reviewer", ""),
                        "modes": ["offline", "live"], "setup": {},
                        "turns": [{"user": t} for t in turns],
                        "expect": {
                            "logs": logs,
                            "allowed_tools": [t for a in actions for t in ACTIONS[a]],
                            "clarification": row.get("expects_clarification", "").lower() == "yes",
                        },
                        "rubric": row["rubric"],
                    }
                )  # fmt: skip
    return cases, errors


def freeze(path: Path, out: Path) -> list[str]:
    cases, errors = parse(path)
    errors += [f"{c['id']}: needs a reviewer other than the author" for c in cases
               if not c["reviewer"] or c["reviewer"].lower() == c["author"].lower()]  # fmt: skip
    if not MIN_ROWS <= len(cases) <= MAX_ROWS:
        errors.append(f"{len(cases)} valid rows; a frozen set needs {MIN_ROWS}-{MAX_ROWS}")
    if out.exists():
        errors.append(f"{out} already exists: a frozen set is never rewritten, choose a new directory")
    if errors:
        return errors
    out.mkdir(parents=True, exist_ok=False)
    body = "".join(json.dumps(c) + "\n" for c in cases)
    (out / "scenarios.jsonl").write_text(body, encoding="utf-8", newline="\n")
    lock = {"cases": len(cases), "sha256": hashlib.sha256(body.encode()).hexdigest()}
    (out / "lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate or freeze independently authored scenarios")
    ap.add_argument("command", choices=["check", "freeze"])
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.command == "freeze":
        if not args.out:
            ap.error("freeze needs --out")
        errors = freeze(args.csv, args.out)
        print("\n".join(errors) if errors else f"frozen into {args.out}")
    else:
        cases, errors = parse(args.csv)
        print("\n".join([*errors, f"{len(cases)} valid row(s), {len(errors)} problem(s)"]))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
