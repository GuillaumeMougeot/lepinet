# Why did agents working on this repo keep missing key information?

**Kind:** infrastructure · **Status:** RESOLVED (2026-12-04): the shared knowledge was split across private memories and
a stale manual, and the entry points had grown too long to read. Now one tool-neutral manual (`AGENTS.md`, reconciled),
budgets checked by the doc-health test, and a memory cap that no longer rewrites commands.

## The question

The owner (2026-12-04): agents keep missing key information; how should an agent use this repository's knowledge
without forgetting or filling its context window, and can the repo be agent-agnostic?

## What was measured

- **The manual was four months stale.** `CLAUDE.md` said "reconciled through 2026-07-30". It never mentioned
  mini_trainer, the two papers, the ToL model, Otto, or the sessions that share the working tree.
- **Shared knowledge lived in private memory, split between two accounts.** `cco` (the owner's tool) moves sessions
  between two Claude accounts, `~/.claude` (the supervisor) and `~/.claude-ecos` (side sessions). Each keeps its own
  `projects/<repo>/memory/`, and `cco switch` copies a conversation's transcript and per-session files but not that
  folder (read in `cco/claude.py`, `copy_session`). The two stores held 19 and 7 notes, none in common: the shared-tree
  commit procedure, the tmux reporting route, the head names for papers, mini_trainer's role, the owner's preference
  for formulas. Neither account could see the other's.
- **The entry points no longer fit a reading.** `PLAN.md` was 57.7 KB (about 15 k tokens), and one table cell was
  14,873 characters of run history. Six journal entries were over 40 KB, the largest 148 KB (about 38 k tokens), and
  some status lines ran to ten lines. The whole document corpus is about 600 k tokens.
- **The memory-cap hook cost every Bash call a retry in auto mode.** `.claude/hooks/memcap.py` rewrote each command
  (`updatedInput`), and auto mode refuses a command that changed after its review. It also added the cap twice to a
  command that already had it.

## What changed

1. **One manual for every agent.** `AGENTS.md` holds everything; `CLAUDE.md` is `@AGENTS.md` plus Claude Code
   specifics (hooks, `cco`, memory per account). Sections 1, 3, 4 and 5 were reconciled against `PLAN.md`, the journal
   index and RESULTS section 1. The shared rules from both accounts' memories moved in. The session layout, which
   changes, went to `PLAN.md` section 7, and the standing "no higher resolution for ToL" to PLAN section 4. Private
   notes stayed private.
2. **Budgets in `tests/test_doc_health.py`** apply to the files read whole: AGENTS.md 24 k characters, CLAUDE.md 3 k,
   README 8 k, PLAN.md 20 k with lines of at most 1,200, RESULTS section 1 12 k, and journal status blocks 1 k.
   Entries over 40 KB need `## Contents` (`--contents ENTRY` prints it). Searched files get no cap, because a cap
   there would cut results.

   PLAN.md was trimmed to 16 KB; the long version is in `archive/plan/`. Three long status blocks had their findings
   moved, word for word, under `## Answer`. A new check fails when AGENTS.md is reconciled more than 30 days behind
   the newest journal entry.
3. **The memory cap moved to `BASH_ENV`.** `.agents/memcap.sh` is set in `.claude/settings.local.json`; any agent can
   be launched with it. Tested:
   - the cap applies, and a 20 GB allocation raises MemoryError;
   - `memcap-off` opts out, child scripts inherit the cap, and a raised limit carries over to children.

   The hook stays as the fallback and steps aside when `BASH_ENV` is set.

## Not done, and why

- **Skills**: done the same day (owner's go), after the board. There are six in `.agents/skills/`, linked into
  `.claude/skills/`: `ucloud-submit`, `record-result`, `commit-shared-tree`, `report-to-supervisor`,
  `paper-piece`, `refresh-agents-md`. Their procedures left AGENTS.md (now 23.8 k), which lists them for agents
  other than Claude Code. Doc health checks each skill's frontmatter, link and listing.
- **A git pre-commit hook running doc health**, which would protect every agent and human, not only Claude Code.
  Proposed.

## Follow-up, same day: one memory store (owner's go)

- **Both accounts' memory folders for this repo are now symlinks to `.agents/local/memory/`**, which is gitignored
  and machine-local. Every agent on the machine reads one store. The store keeps four notes that must stay out of a
  public repo or are specific to the workstation.
- **The other 23 notes were retired to `.agents/local/memory-archive/2026-12-04/`.** Before archiving, each fact
  was checked against the repo by grep. One retired note was stale: it said `uv sync` was safe again. The repo
  agrees with itself that it is safe in a fresh environment and never on the workstation venv.
- **`cco switch` now merges a project's memory into the target account** (`merge_memory` in
  `~/codes/cco/src/cco/claude.py`, with two offline tests). It copies new notes, newer copies, and missing index
  lines, deletes nothing, and leaves a symlinked folder alone. That covers every other project.
