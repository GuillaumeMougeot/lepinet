---
name: report-to-supervisor
description: Use in a lepinet side session when you have a finding, a finished run, a request, or a question for the owner. Sends it through the agent board in the form the supervisor needs, never by typing into another pane.
---

# Reporting to the supervisor

Every side-session finding goes to the supervisor, the tmux session `lepinet` (owner, 2026-11-15),
whichever paper it bears on. Sessions talk through `.agents/board.py`, whose docstring has the
usage.

1. **Record first** (skill `record-result`). The message points at the RESULTS row or the journal
   entry; the finding lives in the repo, not on the board.
2. **Write one message:**
   - a first sentence that stands alone: what was found, or what is asked;
   - the numbers, with their definitions on first use (formula, threshold, image set);
   - the files touched and the commit hashes, if any;
   - whether it is **information** or **a request from the owner**.

   Paper pieces are the supervisor's to write: send it the claim, numbers, method, limits and files.
3. **Send it:**
   ```bash
   python3 /home/au761367/codes/lepinet/.agents/board.py post --to lepinet --kind info \
     --subject "TL16 scored" "..."        # or the body on stdin; --kind request | handoff
   ```
   Answers to a thread go with `reply THREAD`. A later change to the result is a second, short
   reply, not an edit.
4. **A question only the owner can answer** goes `--to owner --kind decision`, and is mentioned in
   your report. Never put it in a dialog that another agent's keystroke could answer.
5. **Read your own messages** when nudged: `python3 .agents/board.py unread`. Hooks deliver them
   inside this repo.
