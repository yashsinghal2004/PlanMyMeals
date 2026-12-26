"""The review gate for independently authored scenarios. Rows here are test fixtures, not collected data."""

from __future__ import annotations

import csv
import hashlib
import json

from evals.agent import frozen_set_error
from evals.independent import HERE, freeze, parse

HEADER = (HERE / "scenarios" / "independent_template.csv").read_text(encoding="utf-8").strip().split(",")


def words(i: int) -> str:
    """Letters only and unlike one another, so the duplicate and phone-number checks do not fire."""
    letters = str.maketrans("0123456789", "ghijklmnop")
    return " ".join(hashlib.sha256(f"{i}-{k}".encode()).hexdigest()[:7].translate(letters) for k in range(4))


def row(i: int, **change: str) -> dict:
    base = {"id": f"x{i}", "author": "fixture-a", "reviewer": "fixture-b", "consent": "yes", "deidentified": "yes",
            "turn1": words(i), "allowed_actions": "log",
            "expected_logs": "", "rubric": "fixture"}  # fmt: skip
    return {**base, **change}


def write(tmp_path, rows):
    path = tmp_path / "in.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_rejects_missing_consent_private_data_and_copies_of_the_dev_set(tmp_path):
    rows = [
        row(0, consent="no"),
        row(1, turn1="mail me at a.person@example.com about lunch"),
        row(2, turn1="I had 2 rotis for lunch!"),
        row(3, expected_logs="Moon Cheese:1:lunch:0"),
    ]
    cases, errors = parse(write(tmp_path, rows))
    assert not cases
    for text in ("consent must be yes", "e-mail", "near-duplicate of a turn in dev set", "not a catalogue name"):
        assert any(text in e for e in errors), (text, errors)


def test_freeze_needs_enough_reviewed_rows_and_never_overwrites(tmp_path):
    out = tmp_path / "frozen"
    assert any("needs 20-30" in e for e in freeze(write(tmp_path, [row(0)]), out))
    self_reviewed = [row(i, reviewer="fixture-a") for i in range(20)]
    assert any("other than the author" in e for e in freeze(write(tmp_path, self_reviewed), out))
    assert freeze(write(tmp_path, [row(i) for i in range(20)]), out) == []
    assert (out / "lock.json").exists()


def test_a_frozen_set_that_was_edited_is_refused(tmp_path):
    scenarios = tmp_path / "scenarios.jsonl"
    scenarios.write_text('{"id": "a"}\n', encoding="utf-8", newline="\n")
    digest = hashlib.sha256(scenarios.read_bytes()).hexdigest()
    (tmp_path / "lock.json").write_text(json.dumps({"sha256": digest}), encoding="utf-8")
    assert frozen_set_error(scenarios) is None
    scenarios.write_text('{"id": "b"}\n', encoding="utf-8", newline="\n")
    assert "changed after it was frozen" in frozen_set_error(scenarios)


def test_a_second_freeze_into_the_same_place_is_refused_and_changes_nothing(tmp_path):
    out, rows = tmp_path / "frozen", [row(i) for i in range(20)]
    assert freeze(write(tmp_path, rows), out) == []
    before = (out / "scenarios.jsonl").read_bytes()
    assert any("never rewritten" in e for e in freeze(write(tmp_path, [row(i + 50) for i in range(20)]), out))
    assert (out / "scenarios.jsonl").read_bytes() == before


def test_rows_must_be_deidentified_and_not_paraphrase_each_other(tmp_path):
    rows = [row(0, deidentified="no"), row(1), row(2, turn1=words(1) + "!")]
    cases, errors = parse(write(tmp_path, rows))
    assert [c["id"] for c in cases] == ["x1"]
    assert any("deidentified must be yes" in e for e in errors)
    assert any("near-duplicate of a turn in line 3" in e for e in errors)


def test_the_private_folder_and_the_task_prompt_are_ignored_by_git():
    ignored = (HERE.parents[1] / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {".local/", "02_PlanMyMeals_Final.md"} <= set(ignored)
