# Tracing one claim to its raw data

**Claim (README):** on 38 synthetic scenarios the offline assistant went from 29 to 37 completed, and from 3 cases with
unwanted writes to 0. `backend/tests/test_claim_trace.py` recomputes each step below and fails if one stops holding.

| Step | Before | After |
|---|---|---|
| report | `reports/offline_baseline_f9f1cd9_worktree/report.md` | `reports/offline_current/report.md` |
| raw results | `cases.jsonl` in the same folder | same |
| artifacts unchanged since the run | `manifest.json` hashes | same |
| code that was measured | `source.tar.gz`, matching `source_sha256` in `config.json` | `backend/src/planmymeals`, matching `source_sha256` |
| run configuration | `config.json`: revision, dirty flag, scenarios hash, versions, machine, clock | same |

(Paths are under `backend/evals/`.)

## Counterexamples and limits

- **The "before" code is not a commit.** It was an uncommitted working tree on top of `f9f1cd9`; `source.tar.gz` is the
  only copy. It was saved after the run, and matches because the hash in `config.json` was recorded during it.
- **The "after" result is partly fitted.** The Hinglish parser and clarification rules were written after seeing those
  scenarios fail. It is a regression result, not evidence about new phrasings.
- **The author wrote both the scenarios and the fixes.** No independent scenario exists yet.
- **It is the offline assistant**, not a model.
- **One case still fails** (`alias-chawal`).
- **A counterexample the 38 cases missed:** "2 rotis but don't log it" saved the rotis. Fixed afterwards, with a test.
