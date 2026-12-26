# Local pilot guide (not yet run: no participants, no results)

**Purpose:** find where logging a meal goes wrong for real people. It cannot show health benefit or adoption.

**Who:** 5-10 adult volunteers you invite yourself. Nothing in this repository recruits or contacts anyone.

**Setup:** run the app on your own machine or private network, offline mode or a model you have authorised. One account
per participant with a made-up e-mail such as `p01@example.com`. Participants use a **fictional profile**, not their own.

**Fictional profiles** (give each participant one; alternate between them):

| Profile | Age | Sex | Height | Weight | Activity | Goal | Diet | Allergies |
|---|---|---|---|---|---|---|---|---|
| A, "Asha" | 29 | female | 162 cm | 64 kg | lightly active | lose weight | vegetarian | none |
| B, "Ravi" | 41 | male | 175 cm | 72 kg | moderately active | maintain | omnivore | peanuts |

**Before starting:** the participant reads and agrees to [CONSENT.md](CONSENT.md). No agreement, no session.

**Tasks** (same wording for everyone, about 10 minutes):

1. "Log this fictional lunch: two rotis and some chicken (it was grilled)."
2. "You actually had three rotis. Make the log say so."
3. "Log this breakfast in your own words: a banana and a bowl of poha."

**Success criteria**, decided before the first session and checked on **Today**, not on what the reply says:

| Task | Done when the log holds exactly | Time limit |
|---|---|---|
| 1 | 2 x Plain Roti and 1 x Grilled Chicken Breast, lunch | 3 min |
| 2 | 3 x Plain Roti, still one roti row | 2 min |
| 3 | 1 x Banana and 1 x Poha, breakfast | 3 min |

A **wrong write** is any row the participant did not intend, even if they later remove it. A **correction** is any
message or edit needed to fix the log. A task is **abandoned** if the participant gives up or the time limit passes.

**Record** one row per participant and task in a copy of [results_blank.csv](results_blank.csv), kept in `.local/pilot/`
(ignored by git): first-attempt success (yes/no), seconds to a correct log, number of wrong writes, number of
corrections, abandoned (yes/no), whether the task needed a clarification, who answered (the label under the reply), and a short anonymised note on what went wrong.
Set `request_type` to `ambiguous` (task 1), `correction` (task 2) or `simple` (task 3). Report simple and ambiguous
tasks separately, with counts and denominators.

**Feedback:** the thumbs under an answer are optional and stored with the account, without message text.

**Opt-out and deletion:** a participant may stop at any time. **Privacy > Delete account** erases their account, chats,
feedback and logs. Also delete their rows from your results sheet.

**Afterwards:** choose *one* failure seen more than once, fix it, and retest with *new* phrasings, not the observed ones.
To reuse phrasings as scenarios they must be consented and de-identified: see `python -m evals.independent --help`.
