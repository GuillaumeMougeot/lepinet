#!/usr/bin/env python3
"""The agent board: how parallel agent sessions on this machine talk to each other, and to the owner.

Why not tmux keystrokes into another agent's input (the method until 2026-12-04): such a message
- can answer an open dialog on the owner's behalf (2026-11-19);
- can land in the wrong pane (2026-11-21);
- is lost when the receiver crashes or is summarised;
- interrupts the receiver, and leaves no record anyone else can read.

The board is pull-based, persistent and tool-neutral: one markdown file per thread under
`.agents/local/board/` (gitignored, machine-local), readable with `cat` by any agent or human.
Findings still go in the repo (AGENTS.md section 6); the board carries pointers, requests,
handoffs and decisions for the owner.

    board.py post --to lepinet --kind info --subject "TL16 scored" "See RESULTS TL16."   # or body on stdin
    board.py reply THREAD "text"           # goes to everyone else in the thread
    board.py unread                         # print your unread messages and mark them read
    board.py ls [--open] [--kind decision]  # threads; `--kind decision --open` is the owner's queue
    board.py show THREAD | done THREAD | whoami

THREAD is any unique part of a thread id. A session's name is its tmux session name (it survives
`cco switch`); outside tmux set BOARD_NAME. `--to all` reaches everyone; `--to owner` is the
owner's queue, which nobody nudges.

How a receiver learns of a message:
1. **Mid-turn**: a Claude Code session in this repo runs `board.py hook prompt|post-tool|stop`
   (`.claude/settings.json`). New messages join its context after each tool call or prompt.
2. **End of turn**: the stop hook makes it read them before going idle.
3. **Idle, or in a session without the hooks** (another repo, another tool): `post` and `reply`
   nudge the receiver's tmux pane with one line telling it to run `board.py unread`. The nudge is
   skipped if the pane shows a dialog or half-typed input (the owner's), or is a plain shell.
   A busy agent queues the line until its turn ends; a session that also got the message through
   its hooks then finds nothing unread, which costs one short command.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BOARD = Path(os.environ.get("BOARD_DIR") or HERE / "local" / "board")  # empty counts as unset
THREADS, STATE, STAMP = BOARD / "threads", BOARD / "state", BOARD / ".stamp"
KINDS = ("info", "request", "decision", "handoff")
SEP = "\n---\n### "
HEAD = re.compile(r"^(\S+ \S+) · (\S+) → (\S+) · (\S+)$")
#: What a pane shows while a dialog waits for an answer: a keystroke there would answer it.
DIALOG = ("Enter to select", "to navigate", "Esc to cancel", "Type something", "Do you want to")
SHELLS = {"bash", "zsh", "sh", "fish", "dash"}
NUDGE = "[board] New message for you"
HOOK_BUDGET = 4000  # characters of messages a hook puts into context at once


# ------------------------------------------------------------------ storage
def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def threads() -> list[Path]:
    return sorted(THREADS.glob("*.md")) if THREADS.is_dir() else []


def parse(p: Path) -> dict:
    text = p.read_text()
    head, *msgs = text.split(SEP)
    meta = dict(kv.split(": ", 1) for kv in head.split("\n")[2].split(" · "))
    out = []
    for m in msgs:
        first, _, body = m.partition("\n")
        g = HEAD.match(first.strip())
        if g:
            out.append({"at": g[1], "from": g[2], "to": g[3].split(","), "kind": g[4],
                        "body": body.strip()})
    return {"id": p.stem, "subject": head.split("\n")[0].lstrip("# "), "meta": meta, "msgs": out}


def find(part: str) -> Path:
    hits = [p for p in threads() if part in p.stem]
    if len(hits) != 1:
        sys.exit(f"board: {len(hits)} threads match {part!r}; give more of the id (board.py ls)")
    return hits[0]


def append(p: Path, frm: str, to: list[str], kind: str, body: str) -> None:
    with p.open("a") as f:
        f.write(f"{SEP}{now()} · {frm} → {','.join(to)} · {kind}\n\n{body.strip()}\n")
    STAMP.touch()


def load_state(me: str) -> dict:
    f = STATE / f"{me}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def save_state(me: str, st: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    tmp = STATE / f".{me}.json.tmp"
    tmp.write_text(json.dumps(st, indent=0))
    tmp.replace(STATE / f"{me}.json")


def unread(me: str) -> list[tuple[dict, int, dict]]:
    """(thread, index, message) for every message to `me` (or all) that `me` has not read."""
    st, out = load_state(me), []
    for p in threads():
        t = parse(p)
        start = st.get(t["id"], 0)
        for i, m in enumerate(t["msgs"][start:], start=start):
            if m["from"] != me and (me in m["to"] or "all" in m["to"]):
                out.append((t, i, m))
    return out


def mark_read(me: str, items: list[tuple[dict, int, dict]]) -> None:
    st = load_state(me)
    for t, i, _ in items:
        st[t["id"]] = max(st.get(t["id"], 0), i + 1)
    save_state(me, st)


def render(t: dict, m: dict) -> str:
    return (f"[board {t['id']}] {t['subject']}\n{m['at']} · {m['from']} → {','.join(m['to'])} · "
            f"{m['kind']}\n{m['body']}\n(reply: python3 {HERE / 'board.py'} reply {t['id']} \"...\")")


# ------------------------------------------------------------------ identity and nudges
def tmux(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["tmux", *args], capture_output=True, text=True)


def whoami(explicit: str | None = None) -> str | None:
    if explicit or os.environ.get("BOARD_NAME"):
        return explicit or os.environ["BOARD_NAME"]
    pane = os.environ.get("TMUX_PANE")
    r = tmux("display-message", "-p", "-t", pane, "#S") if pane else None
    return r.stdout.strip() if r and r.returncode == 0 and r.stdout.strip() else None


SGR = re.compile(r"\x1b\[([0-9;]*)m")


def suggested(prompt_line: str) -> bool:
    """True if the text after the prompt is drawn dim: Claude Code's input suggestion, which no one typed."""
    rest = prompt_line.split("❯", 1)[1].lstrip(" \xa0")
    m = SGR.match(rest)
    return bool(m) and (m.group(1) == "2" or m.group(1).startswith("2;"))


def nudge_verdict(pane_text: str, command: str) -> str | None:
    """None if a nudge is safe to type into this pane, else why not. Pure, so it is tested.

    ``pane_text`` is ``capture-pane -e``: with colours, so a suggestion (dim) is told from typed text."""
    lines = pane_text.rstrip().split("\n")[-40:]
    plain = [SGR.sub("", ln) for ln in lines]
    if command in SHELLS:
        return "a plain shell"
    if any(d in "\n".join(plain) for d in DIALOG):
        return "a dialog is open"
    prompt = [(ln, raw) for ln, raw in zip(plain, lines) if ln.startswith("❯")]
    pending = prompt[-1][0][1:].strip() if prompt else ""
    # Not typing (2026-12-04): Claude Code's input suggestion, drawn dim, and our own nudge line offered back.
    if pending and not pending.startswith(NUDGE) and not suggested(prompt[-1][1]):
        return "someone is typing"
    return None  # a busy agent queues the line until its turn ends


def nudge(name: str) -> str:
    if name in ("owner", "all"):
        return f"{name}: not nudged"
    target = f"={name}:"
    if tmux("has-session", "-t", f"={name}").returncode != 0:
        return f"{name}: no tmux session; it reads the board when it next runs `unread`"
    command = tmux("display-message", "-p", "-t", target, "#{pane_current_command}").stdout.strip()
    why = nudge_verdict(tmux("capture-pane", "-p", "-e", "-t", target).stdout, command)
    if why:
        return f"{name}: not nudged ({why})"
    line = f"{NUDGE}: run python3 {HERE / 'board.py'} unread"
    tmux("send-keys", "-t", target, "-l", line)
    tmux("send-keys", "-t", target, "Enter")
    return f"{name}: nudged"


# ------------------------------------------------------------------ commands
def cmd_post(a) -> None:
    me = whoami(a.as_)
    if not me:
        sys.exit("board: who are you? run inside tmux, or set BOARD_NAME / --as")
    body = a.body or sys.stdin.read()
    to = [x.strip() for x in a.to.split(",") if x.strip()]
    slug = re.sub(r"[^a-z0-9]+", "-", a.subject.lower()).strip("-")[:40]
    THREADS.mkdir(parents=True, exist_ok=True)
    p = THREADS / f"{datetime.now():%Y%m%d-%H%M%S}-{me}-{slug}.md"
    p.write_text(f"# {a.subject}\n\nstatus: open · kind: {a.kind} · from: {me} · opened: {now()}\n")
    append(p, me, to, a.kind, body)
    mark_read(me, [({"id": p.stem}, 0, {})])
    print(p.stem)
    for n in to:
        print(" ", f"{n}: not nudged (--no-nudge)" if a.no_nudge else nudge(n))


def cmd_reply(a) -> None:
    me, p = whoami(a.as_), find(a.thread)
    if not me:
        sys.exit("board: who are you? run inside tmux, or set BOARD_NAME / --as")
    t = parse(p)
    people = {t["meta"]["from"], *(x for m in t["msgs"] for x in [m["from"], *m["to"]])} - {me}
    to = sorted(people) or ["all"]
    append(p, me, to, a.kind or t["meta"]["kind"], a.body or sys.stdin.read())
    mark_read(me, [(t, len(t["msgs"]), {})])
    for n in to:
        print(" ", f"{n}: not nudged (--no-nudge)" if a.no_nudge else nudge(n))


def cmd_unread(a) -> None:
    me = whoami(a.as_)
    items = unread(me) if me else []
    print("\n\n".join(render(t, m) for t, _, m in items) or "board: nothing unread")
    if items and not a.peek:
        mark_read(me, items)


def cmd_ls(a) -> None:
    for p in threads():
        t = parse(p)
        if (a.open and t["meta"].get("status") != "open") or (a.kind and t["meta"].get("kind") != a.kind):
            continue
        last = t["msgs"][-1] if t["msgs"] else {"at": "", "from": ""}
        print(f"{t['meta'].get('status', '?'):5} {t['meta'].get('kind', '?'):8} {t['id']}  "
              f"({len(t['msgs'])} msg, last {last['at']} by {last['from']})")


def cmd_show(a) -> None:
    t = parse(find(a.thread))
    print(f"# {t['subject']}  [{t['meta'].get('status')}]\n")
    print("\n\n".join(render(t, m) for m in t["msgs"]))


def cmd_done(a) -> None:
    p = find(a.thread)
    p.write_text(p.read_text().replace("status: open", "status: done", 1))
    STAMP.touch()
    print(f"{p.stem}: done")


def cmd_hook(a) -> None:
    """Claude Code hook: put new messages into the session's context. Never fails the session."""
    try:
        data = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        data = {}
    if a.event == "stop" and data.get("stop_hook_active"):
        return
    me = whoami()
    if not me or not STAMP.exists():
        return
    stamp = STAMP.stat().st_mtime
    if load_state(me).get("_checked") == stamp:
        return  # nothing posted since this session's last full check: one stat and one small read
    items = unread(me)
    shown, text = [], []
    for it in items:
        block = render(it[0], it[2])
        if text and sum(map(len, text)) + len(block) > HOOK_BUDGET:
            break
        shown.append(it)
        text.append(block)
    more = len(items) - len(shown)
    mark_read(me, shown)
    if not more:
        st = load_state(me)
        st["_checked"] = stamp
        save_state(me, st)
    if not shown:
        return
    msg = (f"New on the agent board for {me} (AGENTS.md section 5):\n\n" + "\n\n".join(text)
           + (f"\n\n{more} more: run python3 {HERE / 'board.py'} unread" if more else ""))
    if a.event == "stop":
        print(json.dumps({"decision": "block", "reason": msg}))
    else:
        event = {"prompt": "UserPromptSubmit", "post-tool": "PostToolUse"}[a.event]
        print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": msg}}))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--as", dest="as_", help="act as this session name")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("post")
    p.add_argument("--to", required=True)
    p.add_argument("--no-nudge", action="store_true", help="leave delivery to hooks and `unread`")
    p.add_argument("--kind", choices=KINDS, default="info")
    p.add_argument("--subject", required=True)
    p.add_argument("body", nargs="?")
    p = sub.add_parser("reply")
    p.add_argument("thread")
    p.add_argument("--kind", choices=KINDS)
    p.add_argument("--no-nudge", action="store_true")
    p.add_argument("body", nargs="?")
    p = sub.add_parser("unread")
    p.add_argument("--peek", action="store_true", help="do not mark as read")
    p = sub.add_parser("ls")
    p.add_argument("--open", action="store_true")
    p.add_argument("--kind", choices=KINDS)
    for name in ("show", "done"):
        sub.add_parser(name).add_argument("thread")
    sub.add_parser("whoami")
    sub.add_parser("hook").add_argument("event", choices=("prompt", "post-tool", "stop"))
    a = ap.parse_args(argv)
    if a.cmd == "whoami":
        print(whoami(a.as_) or "unknown: run inside tmux, or set BOARD_NAME")
        return
    {"post": cmd_post, "reply": cmd_reply, "unread": cmd_unread, "ls": cmd_ls, "show": cmd_show,
     "done": cmd_done, "hook": cmd_hook}[a.cmd](a)


if __name__ == "__main__":
    main()
