# AGENTS.md — operating manual for an agent working on lepinet

Read at the start of every session by any coding agent (Claude Code through `CLAUDE.md`). Written
for you, not a human: what this project is, how it thinks, what must never be done, and what you owe
the documentation before you finish.

**This file is a router, not an encyclopedia.** It holds only what is (a) not derivable from the
code, and (b) needed to avoid a mistake. Depth lives in the files it points at. Do not copy content
here from those files; a duplicated fact is a fact that will go stale in one of its two homes.

---

## 1. What the project is

Hierarchical fine-grained image classification: from one photo, predict a label at every level of a
taxonomy at once. Reference dataset is Lepidoptera — 12,041 species / 4,333 genera / 102 families,
6.3 M images (5.0 M training rows after the 50-image floor), heavy long tail. The package is generic
over the number and names of levels.

**The project has changed shape twice; internalise both.**
1. It began as a comparison of hierarchical prediction *heads*, and that comparison is a **null
   result**. A model at 0.93 in-distribution scores ~0.70 on trap images, and deployments keep
   meeting species outside the label set. So the subject became **reliable prediction that knows
   what it doesn't know**: open-set detection, rank abstention (back-off), both under domain shift.
   If you find yourself optimising in-distribution accuracy, you are working on the solved part.
2. Since November 2026 the work is three things at once:
   - **One training code base**: new runs go through mini_trainer (section 5), and the `lepinet`
     package is the reference the port was checked against.
   - **A Tree of Life generalist** (ToL v1 `tol-full`, v2 the bundle): an embedding model trained
     on 190 k species at about 2 % of BioCLIP-2's compute. Specialisation techniques (regional list,
     estimated prior, gated labels, TTA, abstention) are weighed against fine-tuned specialists
     (Otto): paper B's story.
   - **Production models and deployments**: Otto for AMI traps, the AMI ERDA labelling, a
     family-level model for a Raspberry Pi.

**Metrics.** In-distribution: **species macro-F1** on the held-out fold (`set == '0'`) over **all**
species, because the tail is the point. Under shift: `probe` and `probe-HO` on held-out trap nights,
calibrated. Papers: mini_metrics' convention (section 5). Compare models on the same classes
(section 4).

## 2. Read this before acting

Always, in this order, before the first substantive action:

1. **`PLAN.md`** — the status board: what is running, what is blocked, which sessions exist, what is
   deliberately not being done. The only file guaranteed to be about *today*.
2. **`RESULTS.md` section 1** — the findings, one line each. This stops you re-deriving or
   contradicting a paid-for result. Section 2 resolves every experiment ID (A1, B8, P5...); letters
   have been reused, so check it. Grep it for an ID; do not read it whole.

Then, by task:

| task | read |
|---|---|
| explain the method to a non-specialist | `docs/concepts.md` — the vocabulary, ground up |
| change training behaviour | `docs/design-decisions.md` — every default has a measured reason |
| change the package | `docs/developer-guide.md` (module map, seams, traps) |
| run an experiment | `dev/README.md`, and the journal entry for the nearest prior question |
| write about results | `paper/DRAFT.md` for claims, `RESULTS.md` for numbers |
| understand a decision | `journal/README.md` — index by kind, chronological by open date |
| cluster work | `ucloud/README.md` |

**Read a journal entry top-down and stop early.** The Status line holds the verdict, `## Answer` the
findings, and `## Contents` (entries over 40 KB) lets you jump to one section.

**Do not reconstruct project history from the conversation, or keep it in an agent's memory.**
`RESULTS.md` §2 records every experiment and its score; `journal/` says why. Anything another session
needs goes in the repo. Private memory (here `.agents/local/memory/`, gitignored, one store for every
agent on this machine) is only for what must stay out of a public repo.

## 3. Invariants — violating these breaks something real

- **Never run `uv sync`** on the training venv. It prunes and breaks torch/torchvision. The venv is
  hand-managed. `journal/engineering/2026-07-16-venv-uv-sync-incident.md`.
- **bf16 for any margin head; fp16 is fine elsewhere** (the headline baseline is fp16). The cosine
  head is forced to fp32 in an adapter, but **ArcFace with a positive margin overflows in fp16
  anyway**; `config.py` warns on the combination. A head that "trains broken" is still this.
- **Never filter the test fold.** `--min-img-per-spc` on evaluation silently drops the tail out of a
  *macro* average and inflates the number by ~3 points. If a score jumps, audit the eval set before
  celebrating. `journal/engineering/2026-07-24-src-lepinet-baseline-port.md`.
- **`ucloud q` only advances when a tick *succeeds*.** Without one, `auto_extend` is inert and
  `--after` jobs never launch, while `ucloud q ls` still looks healthy. Check that it works, not that
  it is scheduled: `ucloud q tick; echo $?` (a successful tick prints nothing). On 2026-08-30 an
  expired token failed every tick and a 40-hour crawl was terminated. Fix: the owner runs `ucloud
  login`. `journal/engineering/2026-07-30-ucloud-queue-daemon.md`.
- **CPU core-hours are scarcer than GPU hours. Compute the cost before submitting any CPU job.**
  Worst case = vCPU x `max_time` (or `hours` without `auto_extend`); put that number in the message
  to the owner. On 2026-08-28 a crawler that needed one or two cores ran on 64 vCPU for 63 h: **4,032
  core-hours, 58 % of the 7,000 allocation**. Size nodes from a measured CPU profile. Over 8 vCPU or
  300 worst-case core-hours needs `# budget-approved: <who/when/why>` in the spec, from the owner
  only. `ucloud/budget_check.py` checks it in CI and as a Claude Code hook; other agents run it
  before submitting.
  `journal/engineering/2026-10-01-the-crawl-that-spent-58-percent-of-the-cpu-budget.md`.
- **Inside a UCloud job, `os.cpu_count()` reports the host's 256 cores, not your allocation.** Read
  `/sys/fs/cgroup/cpu.max` (`effective_cpus()` in `dev/082_tol_crawler.py`) and pin thread pools
  (pyarrow, torch intra-op, BLAS) to it.
- **Workstation: systemd-oomd kills the owner's tmux sessions under memory pressure**, the agent's
  own included (twice on 2026-12-02), and a `systemd-run -p MemoryMax=` cap does not prevent it.
  Every agent shell runs under `ulimit -S -v` 16 GiB, so an allocation past it fails at once: the cap
  is `.agents/memcap.sh`, loaded through `BASH_ENV`, which an agent's launcher must set (Claude Code:
  `CLAUDE.md`). Opt out for one command with `memcap-off` in it (a local CUDA run needs it). Keep
  local jobs streaming and a few GB at most (`dev/085`, `dev/090`, `dev/124 merge`), or use UCloud.
- **Workstation GPU: "Driver/library version mismatch" from `nvidia-smi`** follows unattended driver
  upgrades (2026-07-24, 2026-09-29); training can crash. The fix needs `sudo`: tell the owner, or use UCloud.
- **`data/` is a symlink to machine-local storage and is gitignored.** A clone elsewhere has no runs,
  so every result must be written into `RESULTS.md` §2: it is the only copy that leaves the box.
- **Read UCloud job logs, not job status.** A job reports SUCCESS while the script inside exits 1.
- **Change one factor per run.** The largest jump in the project's history (+4.7 pt) bundled three
  changes and is permanently unattributable. A deliberate bundle (ToL v2) says so in its row.
- **Work on `main`** unless the owner asks otherwise, and never commit or push unless asked.
- **This repo is public.** Unpublished paper text and the owner's private goals stay out of it
  (section 5).
- **No emoji** in structural docs. Enforced by `tests/test_doc_health.py`.

## 4. How this project thinks

These are not style preferences. Each was learned expensively and each has changed a conclusion.

**Write the hypothesis before the result lands.** Open a journal entry while the GPU is busy, state
what you expect and why. When the number arrives you are scoring a prediction instead of
rationalising an outcome. Several entries score their own predictions explicitly; keep doing that.

**A negative result is a result.** Washes, crashes and abandoned directions are kept on purpose —
they cost GPU hours and are the first thing forgotten. `docs/design-decisions.md` section 3 is a list
of things not to buy twice. Add to it.

**Before hunting a bug, check that both numbers mean the same thing.** This class of error has
recurred more than any other here:
- **Levels.** A "0.92 val vs 0.83 test" bug did not exist: one metric averaged three taxonomic
  levels, the other was species-only.
- **Macro convention.** On 2026-11-27, E3's line 1 counted every predicted-only class at F1 0 and
  V0BU's score had none. The resulting 1.5-point "gap" stopped the ToL bundle.
- **Vocabulary.** On 2026-12-01: ToL's head cannot name 286 of the 12,041 Lepidoptera species. On
  all species it trailed the specialists by 1.75; on the species both can name, it led by 0.26.

Compare models on the classes every one of them can name.

**Suspect the measurement before the model.** Three separate times the finding was in the harness,
not the network: the eval-set filter, fastai's hardcoded `num_workers` (a 900x slowdown misdiagnosed
as hardware), and `isinstance(True, int)` feeding a `sqrt`. When a number is surprising, the prior
should be "the measurement is wrong."

**A cheap proxy for an expensive experiment is usually invalid, and you must argue that it is not.**
Two attempts to tune the ArcFace margin cheaply failed for *principled* reasons: a range test
mechanically raises the loss when you add a margin, and a short-horizon grid anti-correlates with
the converged outcome. A test on a trained
model is also not a test of training: undoing the leaky ReLU on saved embeddings showed "no
handicap" (2026-11-26), and retraining without it gained 0.7 to 2.4 points of species F1 (J4).

**Prefer mechanisms that do not need one constant to be right at every level at once.** This single
idea explains two separate results: why oversampling beat logit adjustment, and why marginalisation
beat per-level heads. It is the closest thing this project has to a design principle.

**A claim phrased as a *definition* still needs a test.** Two claims survived unchallenged for weeks
because they did not look like results: `-max_logit` (it looked like the definition of the score, and
was wrong across a scale change) and "marginalisation is consistent by construction" (it looked like
a theorem, and is false — `max` and `Σ` do not commute over a partition). Both were caught by writing
an assertion that took the words literally. So was a third, the costliest: "frozen trunk"
(2026-11-05). The flag was set and logged, and fastai's `unfreeze()` undid it on every conv
backbone; comparing the trunk's tensors before and after took a minute. If a property cannot be
falsified by a test, it is not a property, it is a hope.

**Prove what you can without a GPU first.** The clean package was made to load the old checkpoint
bit-exactly, so export, prediction and evaluation were all validated before any retraining.

**Closed-set training, open-set model** (owner, said more than once; 2026-11-20). The cosine head
trains an embedding model in a closed-set fashion, as ArcFace does for faces; BioCLIP-2 is no less
closed-set (its text side encodes the taxonomic labels). Never write that our models "cannot do
zero-shot": for an in-vocabulary taxon the head's row plays the text embedding's role, coarser ranks
cover out-of-vocabulary taxa, and the normalised scores do open-set detection. The one real
difference, a prototype for a never-trained name, is worth stating, not more.

**Extension points are registries.** `HEAD_REGISTRY`, `DOMAIN_AUG_REGISTRY`. A `dev/` experiment adds
an entry rather than editing the package, so the default recipe cannot drift under a published
number. Follow this pattern for anything new that is opt-in.

## 5. Working with the owner

Stated preferences, from repeated instruction. Treat as standing orders.

- **Journal everything.** Said more often than anything else. A session that produces results and no
  journal entry has not finished. The owner's own statement is the first rule below.
- **Plan and discuss before coding** on anything sizeable. The owner asks to "step back and redraw
  the landscape" and expects reasoning, alternatives and a recommendation — not a survey.
- **Report reasoning, not just outcomes.** What was surprising, what it means, what it changes.
- **Give the maths.** On first use of a derived measure, state its definition and how it was
  computed: formula, threshold, image set. Keep interpretive claims to what was tested, and mark
  an inference as one (owner, 2026-11-26).
- **During a long run, report only epoch ends and gate results**, as a short table, plus anything the
  owner must do. No interim "nothing new" (owner, 2026-11-29).
- **Compute is not the constraint; experimental hygiene is.** Parallel jobs are fine. Queue evals
  behind training with `--after`. **But do not waste GPU resources**, which ranks above "time matters
  more than GPU-hours" (owner, 2026-11-06): no idle GPUs inside a multi-GPU job; pack only runs of
  matching length.
- **Limit background watchers.** They consume resources. Prefer telling the owner when to check back.
- **Surface your own mistakes plainly.** Several corrections in this project came from the owner
  spotting an implausible number. Say "this was a genuine mistake" and what caused it.
- **Fewer, shorter documents.** The owner found the repo daunting (2026-10-02): one front door
  (`README.md`), one status file, one results file. Before adding a new top-level or folder-level
  document, put the content in an existing one.
- **The owner works in a terminal.** Give local file paths, never "sent you".

### Sessions, the sibling repo and the papers

The current session layout is in `PLAN.md` section 7; these rules hold whatever it is.

- **Several agent sessions share this working tree on `main`.** The supervisor commits; other
  sessions commit nothing unless the owner asks. Other sessions' uncommitted edits are normal: never
  revert or stage them. When asked to commit, commit only your own files and hunks: stage HEAD plus
  your lines (`git hash-object -w`, then `git update-index --cacheinfo`), and read `git show :FILE`
  around every insertion. On 2026-11-15 a hunk-filtered `git apply --unidiff-zero` put a PLAN row
  under the wrong heading, and doc health passed it. An earlier "commit and push" does not cover
  later work.
- **Sessions talk through the agent board**, `.agents/board.py`. It works for any tool or account;
  its docstring has the usage.
  - A session's name is its tmux session name.
  - Post with `post --to NAME --kind info|request|decision|handoff`, and read with `unread`.
  - The board notifies the receiver: hooks deliver during a Claude Code turn here, and the sender's
    tmux nudge reaches the rest.
  - Questions for the owner go `--to owner --kind decision`, never into another agent's open
    dialog. An Enter there answers for the owner (2026-11-19).
  - Do not type into other panes with raw `tmux send-keys`: the nudge checks the pane first.
- **Every side-session finding goes to the supervisor** (owner, 2026-11-15), in one message:
  - a self-contained first sentence;
  - the numbers, the files touched and the commit hashes;
  - whether it is information or an owner request.

  Point to the repo rather than paste: the finding itself belongs in RESULTS or the journal. Paper
  pieces are the supervisor's to write: send it the claim, numbers, method, limits and files.
- **mini_trainer** (`~/codes/mini_trainer`, Asger Svenning's): training runs there since 2026-11-03,
  on `feature/lepinet-integration`, under that repo's `AGENTS.md`; mt may push that branch (owner,
  2026-12-04). Never switch a branch another session uses. Other pushes, PRs, merges need the owner.
- **Two papers since 2026-11-10** (`PLAN.md` section 1). Their headline metric follows
  mini_metrics' convention: predicted-only species counted, `known_only=False`, zero and calibrated
  (owner, 2026-10-22).
  - **A** (hierarchical heads and metrics) is Asger's Overleaf draft. Its copies stay out of git:
    `archive/paper/asger` (gitignored), and the LaTeX rewrite in `~/Documents/paperA_rewrite` (v9,
    final, 2026-11-21). Results on the unlabelled trap nights (Z4-Z14) enter A only by the owner's
    decision.
  - **B** (domain shift) is led by the owner, from `paper/DRAFT.md`.
  - **Pieces** are `paper/merge/NN-slug.tex`. `dev/094_merge_desk.py` builds them into the Merge
    Desk pages ([A](https://claude.ai/artifact/KFNuRZrWnf39pLdUwvPyTP),
    [B](https://claude.ai/artifact/1wbzfCyP1BZEPYdUtb4sLk)), and the title tag `[A]`, `[B]` or
    `[A+B]` picks the desk. The owner pastes them into Overleaf by hand and wants every step
    drafted ahead.
- **In paper text the heads are flat, hierarchical, independent, conditional (and autoregressive).**
  F, BU, I, TD, AR, "bottom-up" and "top-down" are internal names, for RESULTS, the journal and
  run names only (owner, 2026-11-10).

### The owner's standing rules, in the owner's words

Authoritative (formerly `DEVELOPER.md`); where the layout has changed since, the intent stands.

> 0. take note of all README in each subfolders to understand the projects and how to code within it.
> 1. journal everything. Use journal folder to write markdown report about your experiments. Use README files in subfolders journal and dev to register what files in the subfolder are. Use RESULTS.md to report what the trained model folders are. Always consider that you will handout your work to someone else. Take the freedom to write additional documents if needed. Structural doc (README.md, DEV.md, HANDOUT.md etc.) must stay succint while journal or sub-doc can be more verbose.
> 2. use uv and local venv. (currently broken when uv sync and one day this must be fixed)
> 3. use config files to start training.
> 4. use archive folder and its subfolder to store outdated files.
> 5. the main dataset is data/global but it is 5.6 million images, so use smaller datasets to run tests.
> 6. for compute, either use local GPU, if free, for tests or short training and ucloud-api for bigger training.
>
> note: this project has a little sister for using model in a PWA: lepinet-app

## 6. The documentation contract

Each layer has one job and one owner. **No fact lives in two layers.** If content must appear
twice, one copy is a one-line summary that links to the other.

| layer | question | rule |
|---|---|---|
| `AGENTS.md` | how does an agent work here | tool-neutral; `CLAUDE.md` holds only Claude Code specifics |
| `README.md` | what it is, where things stand, what to read, where everything is | the front door; stays short |
| `PLAN.md` | what are we doing now | the only file about today; `Last updated` must move with the work |
| `docs/user-guide.md` | how do I run it | how-to only |
| `docs/developer-guide.md` | how do I change it | architecture and seams |
| `docs/design-decisions.md` | why is the recipe this way | every default, what it was worth, what failed |
| `journal/` | why, as it happened | one file per question; reasoning and dead ends |
| `RESULTS.md` | what is established, and what each experiment ID found | §1 one line per finding; §2 one row per ID + link |
| `paper/DRAFT.md` | what do we claim | only claims that generalise beyond this dataset |

**`journal/`** holds `README.md` (the index) and one `YYYY-MM-DD-question.md` per question, dated by
when it was **opened**, so `ls` reads in the order things were asked, and frozen once `RESOLVED`.
Research entries sit in `journal/`; subproject, infrastructure and incident entries in
`journal/engineering/`. Every archival entry declares `**Kind:**` (`research`, `subproject`,
`infrastructure` or `incident`) and `**Status:**`.

**Budgets, so the entry points stay readable whole** (checked by the doc-health test):
- `AGENTS.md` under 24 k characters, `CLAUDE.md` 3 k, README 8 k, and `RESULTS.md` section 1 12 k.
- `PLAN.md` under 20 k, with no line over 1,200.
- A journal status block under 1,000 characters. Keep the verdict there, and put the findings
  under `## Answer` (or `## Answer so far`) right below it.
- An entry over 40 KB lists its sections under `## Contents` near the top
  (`python tests/test_doc_health.py --contents ENTRY` prints the list).

History goes one layer down: a run's story to its journal entry, its numbers to its RESULTS row.

### What to update, and when

Maintenance is **event-driven, not calendar-driven**. Do these as part of the work, not as a chore
afterwards; a documentation pass scheduled for "later" is one that happens after the reasoning has
been forgotten.

| when this happens | do this, in the same session |
|---|---|
| a run finishes | move its row in `PLAN.md`; add its result to `RESULTS.md` §2 |
| a question is answered | flip its entry to `RESOLVED` with the answer in the status line; update `journal/README.md`'s index row |
| a new question is opened | new dated entry with `**Kind:**`, `**Status:** OPEN`, and the hypothesis *before* results; link it from `journal/README.md` |
| a new experiment ID is created | a row in `RESULTS.md` §2, with an unused letter; fill the result when it lands |
| a finding generalises | add a one-liner to `RESULTS.md` §1, and a section to `paper/DRAFT.md` |
| a default changes | `docs/design-decisions.md`, with what it was worth |
| a trap costs you more than an hour | `docs/design-decisions.md` section 4, or an `incident` entry if it lost a run |
| the plan or the session layout changes | `PLAN.md`, including its `**Last updated:**` date |
| anything is renamed or moved | run `python tests/test_doc_health.py` before committing |

### The check that makes this survive

`python tests/test_doc_health.py` (a pytest file too, so CI enforces it) checks what a machine can:
- journal naming, the `Kind`/`Status` headers, and index completeness;
- that every relative link and wikilink resolves;
- no emoji in structural docs, and the budgets above;
- staleness: `PLAN.md` is not older than the newest journal entry, and this file not 30 days older.

Run it before committing documentation. It cannot check whether a claim is still *true*. That is
what section 7 is for.

## 7. Keeping this file true

**Continuous, and preferred:** when you learn something that would have changed how you started the
session, add it here *then*: a new invariant, a corrected fact, a preference the owner stated. It
costs almost nothing, because you already hold the context that makes the edit correct. Do not put
it only in your tool's private memory (section 2).

**Periodic:** when the project changes shape, when the doc-health check says this file is 30 days
behind the journal, or when the owner asks to "refresh AGENTS.md":
1. Read `PLAN.md`, `journal/README.md` and `RESULTS.md` section 1, plus the body of any entry whose
   status changes a rule.
2. Reconcile sections 1, 3, 4 and 5 against them.
3. Delete what is superseded. This is the step that gets skipped, and it matters most.
4. Move the date below and run the doc-health check.

**What does not belong here:** current results (`RESULTS.md`), the current plan or session layout
(`PLAN.md`), anything a reader could get from the code, or anything specific to one agent tool
(`CLAUDE.md` for Claude Code).

---

**Reconciled:** 2026-12-04 · against `PLAN.md`, the journal index through 2026-12-04, `RESULTS.md`
section 1, and the shared rules both Claude accounts had kept in private memory (moved here that day).
