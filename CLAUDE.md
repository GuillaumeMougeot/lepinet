@AGENTS.md

# Claude Code specifics

Everything about the project and how to work on it is in `AGENTS.md`, imported above and shared with
every agent. This file holds only what is specific to Claude Code; keep it that way (budget 3 k).

- **Hooks** (`.claude/settings.json`):
  - `ucloud/budget_check.py --hook` blocks an oversized UCloud submission.
  - `.claude/hooks/memcap.py` is the memory-cap fallback for a session started without `BASH_ENV`.
  - `.agents/board.py hook prompt|post-tool|stop` delivers agent-board messages during a turn,
    and holds a turn's end until they are read.

  Hooks load when a session starts.
- **The memory cap is set by `BASH_ENV`** in `.claude/settings.local.json`, which is machine-local
  and gitignored. On a new machine, add `"env": {"BASH_ENV": "<repo>/.agents/memcap.sh"}` there.
  It applies from a session's next start.
- **Both Claude accounts share one auto memory.** On the owner's workstation, `cco` moves sessions
  between two accounts (`~/.claude` and `~/.claude-ecos`), and each account has its own memory
  folder per project. Until 2026-12-04 the two had drifted apart (19 and 7 notes, none in common).
  For this repo, both folders are now symlinks to `.agents/local/memory/`. That store is
  machine-local and gitignored, so other tools can read it too. Retired notes are in
  `.agents/local/memory-archive/`. Memory holds only what must stay out of the public repo; what
  another session needs goes in the repo (`AGENTS.md` section 2). Run each conversation on one
  account at a time: `cco switch` leaves the old copy in place.
- **ListAgents and SendMessage reach only sessions on the same account.** Use the agent board
  (`AGENTS.md` section 5), which reaches every session.
