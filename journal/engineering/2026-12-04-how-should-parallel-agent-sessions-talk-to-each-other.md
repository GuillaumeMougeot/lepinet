# How should parallel agent sessions talk to each other?

**Kind:** infrastructure · **Status:** RESOLVED (2026-12-04): through a board of plain-file threads (`.agents/board.py`),
read when the receiver is ready rather than typed into it. Receivers are notified three ways: hooks during a turn, a
stop hook at its end, and a checked tmux nudge when idle.

## The question

Several sessions (the supervisor `lepinet`, `mt`, `nemo`, `tol`, numbered side sessions) run at once on two Claude
accounts and must exchange findings, requests and handoffs. Until today they typed into each other's tmux panes, or
used SendMessage, which reaches only sessions on the same account. The owner asked for best practice, then for the
board, and asked whether a receiver is still notified.

## What went wrong before

- 2026-11-19: a message's Enter landed in an open dialog and answered an owner's decision (shard vs staged loader).
- 2026-11-21: `tmux send-keys -t lepinet` prefix-matched the sender's own session and typed a report into its own input.
- 2026-12-04: the documented `capture-pane -t '=lepinet'` fails; a pane target needs `'=lepinet:'`.
- Typed messages leave no record. They interrupt the receiver, and they are lost if it crashes or is summarised.

## The design, and why

1. **Shared state first, messages second.** Findings belong in RESULTS and the journal, so a message carries a
   pointer, a request, a handoff or a question for the owner. This keeps the board small and the repo the
   authority.
2. **Delivery is pull, with notification.** `.agents/local/board/threads/*.md` is gitignored and machine-local. It
   holds one markdown thread per subject, append-only, readable by any agent or by the owner with `cat`. Each
   reader's progress is a small JSON file. A session's name is its tmux session name, which survives
   `cco switch`.
3. **Notification**, the owner's question:
   - **during a turn**, Claude Code hooks in this repo add new messages to the context: `UserPromptSubmit` and
     `PostToolUse`. A check is one `stat` and one small read when nothing is new: 30 ms per tool call, measured.
   - **at the end of a turn**, the `Stop` hook holds the session until it has read them. A guard stops it from
     looping.
   - **when idle, or in a session without the hooks** (mini_trainer's `mt` and `nemo`, another tool), the sender
     types one line into the receiver's pane asking it to run `board.py unread`. The line is not sent if the pane
     shows a dialog, half-typed input or a plain shell. A busy agent queues the line.
4. **Questions for the owner** go `--to owner --kind decision`; `ls --open --kind decision` is the owner's queue.

Considered and not taken: an MCP mail server (more moving parts for a dozen sessions on one machine), and SQLite
(files can be read with `cat` and need no tool).

## Checks

`tests/test_board.py`, 14 offline cases:
- delivery reaches the receiver once, and a reply goes to everyone else in the thread;
- the owner's queue lists open decisions;
- a hook delivers once and then costs only a stat;
- posting does not hide messages already waiting (a bug in the first draft, caught on re-reading);
- the stop hook does not loop, and a flood is spread over several hook calls;
- six pane states for the nudge.

Live: a nudge typed into a throwaway tmux session, an absent session reported as such, and the owner not nudged.

**The hooks load while a session is running.** A message posted with `--no-nudge` came into this session's context
straight after the tool call that posted it, with no restart. An earlier test seemed to show the hook dead: it was a
race with the sender's own nudge, which the prompt hook delivered first. Sessions in this repo therefore have the
hooks already. Sessions in mini_trainer (`mt`, `nemo`) need the same three hooks in
`~/codes/mini_trainer/.claude/settings.local.json` (gitignored), with the absolute path to `board.py`. Until then
only the nudge reaches them.

A trap found on the way: running `board.py hook ...` by hand as another session marks that session's messages read.
A hook call is a delivery, not a dry run.
