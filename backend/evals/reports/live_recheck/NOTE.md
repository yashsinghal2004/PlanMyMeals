# Targeted live recheck (openai/gpt-oss-120b via Groq, 2026-12-24)

Two synthetic, agent-authored cases rerun after the prompt and "cancel" fixes. Client retries off; combined cap 20 calls.

| Run | Cases | Outcome |
|---|---|---|
| `a` | clarify-resubmit, repeat-meal | clarify-resubmit passed (model + code). repeat-meal fell back: not a model result. |
| `b` | repeat-meal | Second turn fell back: not a model result. |
| `c` | repeat-meal, 75 s between turns | Passed with the model on both turns; two rows saved. |

Each case has one model pass, so this is not a reliability rate. Run `c` used a scratchpad wrapper that waited
between turns and logged provider errors (none occurred). The earlier errors were not captured; a per-minute token
limit is the likely cause but is unconfirmed.
