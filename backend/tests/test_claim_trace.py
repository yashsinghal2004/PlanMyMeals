"""The README's headline numbers, recomputed from the raw per-case results they claim to come from."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

from evals.agent import source_hash

REPO = Path(__file__).resolve().parents[2]
REPORTS = REPO / "backend" / "evals" / "reports"
BEFORE, AFTER = REPORTS / "offline_baseline_f9f1cd9_worktree", REPORTS / "offline_2026-12-25"
EARLIER = REPORTS / "offline_current"  # superseded by newer code, kept unaltered


def _text(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def _score(run: Path) -> tuple[int, int, int]:
    rows = [json.loads(line) for line in (run / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    scored = [r for r in rows if not r["scorer_check"]]
    return len(scored), sum(r["passed"] for r in scored), sum(r["unwanted_rows"] > 0 for r in scored)


def test_readme_claim_matches_the_raw_results():
    total, before, unwanted_before = _score(BEFORE)
    _, after, unwanted_after = _score(AFTER)
    readme = " ".join((REPO / "README.md").read_text(encoding="utf-8").split())
    assert f"on {total} synthetic development scenarios" in readme
    assert f"went from {before} to {after} completed" in readme
    assert f"from {unwanted_before} cases with unwanted writes to {unwanted_after}" in readme


def test_saved_runs_are_unaltered_and_their_code_is_the_code_they_name():
    for run in (BEFORE, AFTER, EARLIER):
        for name, digest in json.loads((run / "manifest.json").read_text(encoding="utf-8")).items():
            assert hashlib.sha256(_text(run / name)).hexdigest() == digest, f"{run.name}/{name}"
    assert json.loads((AFTER / "config.json").read_text(encoding="utf-8"))["source_sha256"] == source_hash()


def test_the_preserved_baseline_source_is_the_one_that_was_measured():
    digest = hashlib.sha256()
    with tarfile.open(fileobj=io.BytesIO((BEFORE / "source.tar.gz").read_bytes())) as archive:
        root = "src/planmymeals/"
        files = {m.name[len(root) :]: m for m in archive.getmembers() if m.isfile() and m.name.startswith(root)}
        for name in sorted((n for n in files if n.endswith((".py", ".csv", ".json"))), key=lambda n: n.split("/")):
            digest.update(name.encode())
            digest.update(archive.extractfile(files[name]).read().replace(b"\r\n", b"\n"))  # type: ignore[union-attr]
    config = json.loads((BEFORE / "config.json").read_text(encoding="utf-8"))
    assert digest.hexdigest() == config["source_sha256"]


def test_the_live_rerun_that_is_not_a_model_result_is_categorised_as_the_readme_says():
    rows = [
        json.loads(line)
        for line in (REPORTS / "live_after_fix" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 38 and sum(r["fallback"] or r["provider_error"] for r in rows) == 32
    clean = [r for r in rows if not (r["fallback"] or r["provider_error"])]
    assert sum(r["providers"] == ["code"] for r in clean) == 1 and len(clean) == 6  # 5 from the model, 1 from code
    readme = " ".join((REPO / "README.md").read_text(encoding="utf-8").split())
    assert "32/38 hit errors or fallback" in readme
