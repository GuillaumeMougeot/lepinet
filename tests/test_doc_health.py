"""Machine-checked documentation hygiene — so drift is *detected*, not remembered.

This repository carries an unusual amount of prose: a journal, a paper draft, the README, the
results registry, the docs pages. That is deliberate (see `AGENTS.md`), but prose rots silently —
a renamed file breaks twenty links, a finished run leaves `PLAN.md` describing a world that no
longer exists, a new journal entry never reaches the index.

Discipline does not scale to that. Checks do. Everything below is a rule that can be violated by
accident and confirmed by a machine; anything requiring judgement is deliberately *not* here.

    python tests/test_doc_health.py           # report, exit 1 on failure
    python tests/test_doc_health.py --quiet   # silent unless something is wrong
    python tests/test_doc_health.py --contents journal/ENTRY.md   # '## Contents' for a big entry
    pytest -q tests/test_doc_health.py        # the same checks as a test; CI runs this

Lived in `dev/060_doc_health.py` until 2026-10-02. It is long-term repository tooling, not an
experiment (dev/) and not part of the installed package (src/), so it sits with the tests it is.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOURNAL = ROOT / "journal"
#: Journal entries that are not research (subprojects, infrastructure, incidents) live here.
JOURNAL_ENGINEERING = JOURNAL / "engineering"
#: The status board, the one file meant to be true today. At the repo root since 2026-10-02.
PLAN = ROOT / "PLAN.md"

#: Files in journal/ that are living documents: no date, kept current, never frozen.
LIVING = {"README.md"}
#: The four kinds an archival entry may declare. See AGENTS.md for what each means.
KINDS = {"research", "subproject", "infrastructure", "incident", "living"}
DATED = re.compile(r"^(\d{4})-(\d{2})-(\d{2})-.+\.md$")

#: Docs a newcomer or reviewer reads. The owner asked for no emoji in these; the journal is
#: historical record and is left alone.
STRUCTURAL = ["README.md", "PLAN.md", "RESULTS.md", "AGENTS.md", "CLAUDE.md", "journal/README.md",
              "paper/DRAFT.md"]
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF️]")

# Skip generated/vendored trees. `data` is a symlink to machine-local storage.
SKIP = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache",
        "data", "archive", "lepinet.egg-info", "mini_trainer", "mini_metrics", "lepinet-app"}


def md_files() -> list[Path]:
    # `archive` is skipped only at the top level: journal/engineering/ holds live, linked entries.
    # `.agents/local` is machine-local and gitignored (the agents' shared memory): not documentation.
    return [p for p in ROOT.rglob("*.md")
            if p.relative_to(ROOT).parts[0] != "archive"
            and p.relative_to(ROOT).parts[:2] != (".agents", "local")
            and not any(part in SKIP - {"archive"} for part in p.relative_to(ROOT).parts)]


def journal_entries() -> tuple[list[Path], list[Path]]:
    """(living, archival) — the two tiers, split by naming convention."""
    files = sorted([*JOURNAL.glob("*.md"), *JOURNAL_ENGINEERING.glob("*.md")])
    return ([p for p in files if p.name in LIVING],
            [p for p in files if p.name not in LIVING])


# --------------------------------------------------------------------------- checks
# Each check appends human-readable failures. A check that cannot fail mechanically does not
# belong here -- judgement lives in AGENTS.md, not in an assertion.

def check_journal_naming(fail):
    _, archival = journal_entries()
    for p in archival:
        if not DATED.match(p.name):
            fail(f"journal/{p.name}: not YYYY-MM-DD-question.md, and not a known living doc "
                 f"({sorted(LIVING)}). Date it by when the question was *opened*.")


def check_kind_and_status(fail):
    _, archival = journal_entries()
    for p in archival:
        head = "\n".join(p.read_text().split("\n")[:12])
        m = re.search(r"\*\*Kind:\*\*\s*([a-z]+)", head)
        if not m:
            fail(f"journal/{p.name}: no '**Kind:**' in the first 12 lines (one of {sorted(KINDS)}).")
        elif m.group(1) not in KINDS:
            fail(f"journal/{p.name}: unknown kind {m.group(1)!r}; expected one of {sorted(KINDS)}.")
        if "**Status:**" not in head:
            fail(f"journal/{p.name}: no '**Status:**' in the first 12 lines "
                 f"(OPEN / RESOLVED / SUPERSEDED + the answer).")


def check_index_complete(fail):
    """Every journal file must be reachable from journal/README.md, or it is effectively lost."""
    text = (JOURNAL / "README.md").read_text()
    living, archival = journal_entries()
    missing = [p.name for p in living + archival
               if p.name != "README.md" and p.name not in text]
    for name in missing:
        fail(f"journal/{name}: not linked from journal/README.md -- unreachable from the map.")


def check_links(fail):
    """Every relative markdown link and every [[wikilink]] must resolve."""
    link = re.compile(r"\[[^\]]*\]\(([^)#\s]+\.md)(?:#[^)]*)?\)")
    wiki = re.compile(r"\[\[([0-9]{4}-[0-9]{2}-[0-9]{2}-[A-Za-z0-9._-]+|PLAN)\]\]")
    for p in md_files():
        text = p.read_text()
        # Full GitHub URLs into this repo (docs/ pages must use them) are checked like relative
        # links: moving a file breaks them just as silently.
        for path in re.findall(r"github\.com/GuillaumeMougeot/lepinet/blob/main/([^)#\s]+)", text):
            if not (ROOT / path).exists():
                fail(f"{p.relative_to(ROOT)}: broken repo URL -> {path}")
        for target in link.findall(text):
            if target.startswith(("http://", "https://")):
                continue
            if not (p.parent / target).resolve().exists():
                fail(f"{p.relative_to(ROOT)}: broken link -> {target}")
        for name in wiki.findall(text):
            if name == "PLAN":
                if not PLAN.exists():
                    fail(f"{p.relative_to(ROOT)}: broken wikilink -> [[PLAN]]")
                continue
            if not any((d / f"{name}.md").exists() for d in (JOURNAL, JOURNAL_ENGINEERING)):
                fail(f"{p.relative_to(ROOT)}: broken wikilink -> [[{name}]]")


def check_no_emoji(fail):
    for rel in STRUCTURAL:
        p = ROOT / rel
        if not p.exists():
            continue
        hits = sorted(set(EMOJI.findall(p.read_text())))
        if hits:
            fail(f"{rel}: emoji {' '.join(repr(c) for c in hits)} -- the owner asked for none in "
                 f"structural docs. Use words.")


def check_plan_is_current(fail):
    """`PLAN.md` claims to be true *today*. If a journal entry is newer, it probably is not.

    This is the one check that catches the failure mode that actually matters: work happened and
    the status board was not updated. It cannot prove PLAN.md is right -- only that it has been
    touched since the most recent thing that could have invalidated it.
    """
    plan = PLAN
    if not plan.exists():
        fail("PLAN.md is missing -- it is the entry point for 'where are we'.")
        return
    m = re.search(r"\*\*Last updated:\*\*\s*(\d{4}-\d{2}-\d{2})", plan.read_text())
    if not m:
        fail("PLAN.md: no '**Last updated:** YYYY-MM-DD' in the header.")
        return
    updated = date.fromisoformat(m.group(1))
    _, archival = journal_entries()
    newest = max((date(*map(int, DATED.match(p.name).groups()))
                  for p in archival if DATED.match(p.name)), default=updated)
    if newest > updated:
        fail(f"PLAN.md last updated {updated}, but journal entries exist from {newest}. "
             f"Work landed without the status board moving.")


#: How far the agents' manual may lag the newest journal entry before a refresh is due.
MANUAL_LAG_DAYS = 30


def check_manual_is_reconciled(fail):
    """`AGENTS.md` is reconciled against the journal from time to time (its section 7).

    Its footer had said "reconciled through 2026-07-30" for four months while training moved to
    another repository, two papers split off and a new model family arrived; none of it was in the
    file every session reads first. This does not check the file is right, only that someone
    re-read the journal against it recently enough.
    """
    p = ROOT / "AGENTS.md"
    if not p.exists():
        fail("AGENTS.md is missing -- it is every agent's operating manual.")
        return
    m = re.search(r"\*\*Reconciled:\*\*\s*(\d{4}-\d{2}-\d{2})", p.read_text())
    if not m:
        fail("AGENTS.md: no '**Reconciled:** YYYY-MM-DD' in its footer.")
        return
    done = date.fromisoformat(m.group(1))
    _, archival = journal_entries()
    newest = max((date(*map(int, DATED.match(q.name).groups()))
                  for q in archival if DATED.match(q.name)), default=done)
    if (newest - done).days > MANUAL_LAG_DAYS:
        fail(f"AGENTS.md reconciled {done}, journal entries exist from {newest}: over "
             f"{MANUAL_LAG_DAYS} days. Refresh it (its section 7).")


def check_math_renders(fail):
    """LaTeX that a terminal shows fine and GitHub silently refuses to render.

    GitHub's MathJax subset rejects some macros outright ("The following macros are not allowed:
    operatorname"), needs `$$` alone on its own line for display math, and cannot parse an inline
    `$...$` that spans a newline -- which markdown reflowing produces very easily. All three fail
    *silently* in the sense that nothing is wrong locally; the equation just does not appear.
    Found the hard way on 2026-08-28, when six equations in the paper had never rendered.
    """
    blocked = ["\\operatorname", "\\lVert", "\\rVert", "\\substack", "\\bm{", "\\\\[",
               "\\mathbb{1}", "\\overset"]
    for rel in ["paper/DRAFT.md", "docs/concepts.md", "README.md"]:
        p = ROOT / rel
        if not p.exists():
            continue
        for n, line in enumerate(p.read_text().split("\n"), 1):
            for b in blocked:
                if b in line:
                    fail(f"{rel}:{n}: {b!r} is not in GitHub's MathJax subset -- "
                         f"use \\mathrm{{}}, \\|, or plain \\\\.")
            if "$$" in line and line.strip() != "$$":
                fail(f"{rel}:{n}: `$$` must be alone on its line for GitHub to render a display "
                     f"block.")
            stripped = re.sub(r"\$\$.*?\$\$", "", line)
            if len(re.findall(r"(?<!\$)\$(?!\$)", stripped)) % 2:
                fail(f"{rel}:{n}: inline math spans a line break; GitHub renders it as literal "
                     f"text. Keep `$...$` on one line.")


def check_docs_site_links(fail):
    """Pages in docs/ are built by `mkdocs build --strict`, which aborts on any relative link that
    leaves docs/. Link to the rest of the repo with a full GitHub URL instead. The Docs workflow
    failed on exactly this on 2026-10-02."""
    link = re.compile(r"\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)")
    docs = ROOT / "docs"
    for p in docs.glob("*.md"):
        for target in link.findall(p.read_text()):
            if re.match(r"^[a-z]+:", target):
                continue
            if docs not in (p.parent / target).resolve().parents and (p.parent / target).resolve() != docs:
                fail(f"docs/{p.name}: relative link leaves docs/ -> {target}; mkdocs --strict "
                     f"rejects it. Use https://github.com/GuillaumeMougeot/lepinet/blob/main/...")


#: Files an agent reads whole at the start of a session (AGENTS.md section 2), in characters.
#: Searched files (RESULTS.md section 2, dev/README.md, journal bodies) get no cap: a cap there
#: would cut results, and an agent greps them instead. What grows past these belongs one layer
#: down: a journal entry, a RESULTS row, the archive (2026-12-04: PLAN.md had reached 57 KB, one
#: table cell 14,873 characters, and every session paid ~15 k tokens to read run histories).
BUDGETS = {"AGENTS.md": 24_000, "CLAUDE.md": 3_000, "README.md": 8_000, "PLAN.md": 20_000}
PLAN_LINE = 1_200
RESULTS_S1 = 12_000
#: The Kind/Status header block of a journal entry, up to its first blank line.
STATUS_BLOCK = 1_000
#: Past this size a journal entry must list its sections near the top, so a reader can jump.
BIG_ENTRY, CONTENTS_WITHIN = 40_000, 100


def contents_block(p: Path) -> str:
    """The `## Contents` list for a journal entry: its second-level headings, in order."""
    heads = [h for h in re.findall(r"^## (.+)$", p.read_text(), re.M)
             if h.strip() not in ("Contents", "Answer", "Answer so far")]
    return "## Contents\n\n" + "\n".join(f"- {h.strip()}" for h in heads) + "\n"


def check_budgets(fail):
    """The entry points stay small enough to read whole; history moves one layer down."""
    for rel, cap in BUDGETS.items():
        p = ROOT / rel
        if p.exists() and len(p.read_text()) > cap:
            fail(f"{rel}: {len(p.read_text()):,} characters, budget {cap:,}. Move history to the "
                 f"journal entry or RESULTS row it belongs to.")
    if PLAN.exists():
        for n, line in enumerate(PLAN.read_text().split("\n"), 1):
            if len(line) > PLAN_LINE:
                fail(f"PLAN.md:{n}: line of {len(line):,} characters, budget {PLAN_LINE:,}. A row is "
                     f"what, state, next and a link; the story goes in the journal.")
    results = ROOT / "RESULTS.md"
    if results.exists():
        s1 = results.read_text().split("\n## 2.")[0]
        if len(s1) > RESULTS_S1:
            fail(f"RESULTS.md section 1: {len(s1):,} characters, budget {RESULTS_S1:,}. One line "
                 f"per finding; the detail is in the row it cites.")
    _, archival = journal_entries()
    for p in archival:
        text = p.read_text()
        i = text.find("**Status:**")
        if i >= 0:
            block = text[text.rfind("\n\n", 0, i) + 1:].lstrip("\n").split("\n\n")[0]
            if len(block) > STATUS_BLOCK:
                fail(f"{p.relative_to(ROOT)}: status block of {len(block):,} characters, budget "
                     f"{STATUS_BLOCK:,}. Keep the verdict there; put the findings under "
                     f"'## Answer' (or '## Answer so far') right below.")
        if len(text) > BIG_ENTRY:
            head = text.split("\n")[:CONTENTS_WITHIN]
            if "## Contents" not in head:
                fail(f"{p.relative_to(ROOT)}: {len(text):,} characters and no '## Contents' in its "
                     f"first {CONTENTS_WITHIN} lines. Paste the output of "
                     f"`python tests/test_doc_health.py --contents {p.relative_to(ROOT)}`.")


def check_skills(fail):
    """Every skill in `.agents/skills/` is well formed, reachable by Claude Code and listed in AGENTS.md.

    A skill nobody can find is a procedure that will be re-derived: the frontmatter's `description`
    is what makes a tool load it, the `.claude/skills/` link is how Claude Code sees it, and the
    mention in AGENTS.md is how any other agent does.
    """
    manual = (ROOT / "AGENTS.md").read_text() if (ROOT / "AGENTS.md").exists() else ""
    for d in sorted((ROOT / ".agents" / "skills").glob("*/")):
        f = d / "SKILL.md"
        if not f.exists():
            fail(f".agents/skills/{d.name}: no SKILL.md.")
            continue
        head = f.read_text().split("---")
        meta = dict(re.findall(r"^(name|description):\s*(.+)$", head[1] if len(head) > 2 else "", re.M))
        if meta.get("name") != d.name:
            fail(f".agents/skills/{d.name}/SKILL.md: frontmatter 'name' must be {d.name!r}.")
        if len(meta.get("description", "")) < 40:
            fail(f".agents/skills/{d.name}/SKILL.md: frontmatter needs a 'description' saying when to use it.")
        link = ROOT / ".claude" / "skills" / d.name
        if not (link / "SKILL.md").exists():
            fail(f".claude/skills/{d.name}: missing; `ln -s ../../.agents/skills/{d.name} .claude/skills/`.")
        if f"`{d.name}`" not in manual:
            fail(f"AGENTS.md does not list skill `{d.name}` (section 2).")


CHECKS = [check_journal_naming, check_kind_and_status, check_index_complete,
          check_links, check_docs_site_links, check_no_emoji, check_plan_is_current, check_math_renders,
          check_budgets, check_manual_is_reconciled, check_skills]


def run() -> list[str]:
    failures: list[str] = []
    for check in CHECKS:
        check(failures.append)
    return failures


def test_docs_are_healthy():
    failures = run()
    assert not failures, "documentation drift:\n  - " + "\n  - ".join(failures)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--contents", metavar="ENTRY", help="print the '## Contents' block for a journal entry")
    a = ap.parse_args()
    if a.contents:
        print(contents_block(ROOT / a.contents))
        return
    failures = run()
    if failures:
        print(f"doc health: {len(failures)} problem(s)\n")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    if not a.quiet:
        living, archival = journal_entries()
        print(f"doc health: OK  ({len(archival)} archival entries, {len(living)} living, "
              f"{len(md_files())} markdown files checked)")


if __name__ == "__main__":
    main()
