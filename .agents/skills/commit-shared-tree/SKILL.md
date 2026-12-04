---
name: commit-shared-tree
description: Use when asked to commit or push in lepinet, whose working tree on main is shared by several agent sessions with uncommitted edits. Commits only what you were asked to, stages hunks safely, and checks the staged tree.
---

# Committing in the shared working tree

Several sessions edit the same files on `main` (`AGENTS.md` section 5; the layout is in `PLAN.md`
section 7). The supervisor normally commits. Commit only when asked: an earlier "commit and push"
does not cover later work.

1. **Announce it on the agent board** to the supervisor, and ask it to hold its commits:
   `python3 .agents/board.py post --to lepinet --kind info --subject "Committing now" "..."`.
2. **Decide the scope.** By default it is your own files and hunks. If your files only make sense
   with others' work, for example a link to their uncommitted journal entry, say so and commit
   theirs as a separate commit first (2026-12-04 did this).
3. **Never revert or stage another session's edit by accident.** To stage only your lines of a
   shared file, build the content you want (HEAD plus your lines) and stage it without touching the
   working copy:
   ```bash
   git show HEAD:FILE > /tmp/x && <apply your edit to /tmp/x>
   git update-index --cacheinfo 100644,$(git hash-object -w /tmp/x),FILE
   ```
   Then read `git show :FILE` around every insertion. A hunk-filtered `git apply --unidiff-zero`
   put a PLAN row under the wrong heading on 2026-11-15, and doc health passed it.
4. **Scan before a push** (the repo is public): no credentials, share ids, unpublished paper text
   or the owner's private notes (`git diff --cached`; `.agents/local/` is gitignored).
5. **Check:** run `python tests/test_doc_health.py` and the relevant tests. Write the commit message
   from the journal entries and RESULTS rows, and end it with the attribution line the harness gives.
6. **Push, then post the hashes on the board.**
