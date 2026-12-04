---
name: record-result
description: Use in lepinet when a run finishes, a number lands, a question is answered, a new experiment ID or question is opened, or the plan changes. Writes the result into RESULTS.md, PLAN.md and the journal in the same session, inside the size budgets.
---

# Recording a result

The contract is the table "What to update, and when" in `AGENTS.md` section 6. This is how to carry
it out without breaking the budgets the doc-health test enforces.

1. **Check the number means what you think** before writing it (`AGENTS.md` section 4): the same
   classes, the same macro convention, and the test fold unfiltered.
2. **`RESULTS.md` section 2**: one row per experiment ID, under its letter's heading. Grep first:
   letters were reused. The row says what was run (one factor), the numbers in the section's
   columns, and a link to the journal entry. A deliberate bundle says so in the row.
3. **The journal entry** (`journal/` for research; `journal/engineering/` for subproject,
   infrastructure and incident):
   - A new question: `YYYY-MM-DD-question.md` dated by when it was opened, `**Kind:**`,
     `**Status:** OPEN`, and the hypothesis *before* the result.
   - An answer: score the prediction, and flip the status to `RESOLVED (date): <verdict>`. The
     status block stays under 1,000 characters; findings go under `## Answer` right below it.
   - Over 40 KB: add `## Contents` (`python tests/test_doc_health.py --contents ENTRY`).
   - Update the entry's row in `journal/README.md`; a new entry needs one.
4. **`PLAN.md`**: move the run's row (running to done, or out), with what, state, next and a link,
   and no history in it. Under 20,000 characters, no line over 1,200. Move `**Last updated:**`.
5. **A finding that generalises**: one line in `RESULTS.md` section 1 (budget 12,000 characters),
   and a section in `paper/DRAFT.md` if it is a claim beyond this dataset.
6. **A default that changed**: `docs/design-decisions.md`, with what it was worth.
7. **Run `python tests/test_doc_health.py`.** If you are a side session, tell the supervisor
   (skill `report-to-supervisor`).
