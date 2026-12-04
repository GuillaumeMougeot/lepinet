---
name: refresh-agents-md
description: Use when the owner asks to refresh AGENTS.md (or CLAUDE.md), when the doc-health check says AGENTS.md is reconciled more than 30 days behind the journal, or after the project changes shape. Reconciles the agents' manual with the journal and deletes what is superseded.
---

# Refreshing AGENTS.md

`AGENTS.md` is every agent's manual; `CLAUDE.md` imports it and adds only Claude Code specifics. Its
section 7 says when to refresh it. This skill holds the procedure.

1. **Read** `PLAN.md`, `journal/README.md` (every entry's status line, from the date in AGENTS.md's
   `**Reconciled:**` footer onward) and `RESULTS.md` section 1. Read the body of an entry only when
   its status changes a rule, an invariant or the project's shape.
2. **Read the shared memory** in `.agents/local/memory/`. A note that holds shared knowledge moves
   into the repo, and its file goes to `.agents/local/memory-archive/`. Private notes stay.
3. **Reconcile** sections 1 (what the project is), 3 (invariants), 4 (how it thinks) and 5 (the
   owner, sessions, papers). Each rule keeps its date and the incident or owner statement behind it.
4. **Delete what is superseded.** This is the step that gets skipped, and it matters most. The
   budget is 24,000 characters: anything current goes to `PLAN.md`, a procedure to a skill in
   `.agents/skills/`, and history to the journal.
5. **Move the `**Reconciled:**` date**, run `python tests/test_doc_health.py`, and post a summary
   to the supervisor on the board.
