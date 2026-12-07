"""The agent board (`.agents/board.py`): post, reply, unread, the hooks' delivery, the nudge's safety.

Offline: a temporary board folder, session names from BOARD_NAME, and no tmux (nudges find no session).
"""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("board", ROOT / ".agents" / "board.py")
board = importlib.util.module_from_spec(spec)
spec.loader.exec_module(board)


@pytest.fixture(autouse=True)
def tmp_board(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "BOARD", tmp_path)
    monkeypatch.setattr(board, "THREADS", tmp_path / "threads")
    monkeypatch.setattr(board, "STATE", tmp_path / "state")
    monkeypatch.setattr(board, "STAMP", tmp_path / ".stamp")
    monkeypatch.setattr(board, "nudge", lambda name: f"{name}: not nudged (test)")


def run(monkeypatch, capsys, me, *argv, stdin=""):
    monkeypatch.setenv("BOARD_NAME", me)
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    board.main(list(argv))
    return capsys.readouterr().out


def test_post_reaches_the_receiver_once(monkeypatch, capsys):
    run(monkeypatch, capsys, "21", "post", "--to", "lepinet", "--subject", "TL16 scored", "See RESULTS TL16.")
    out = run(monkeypatch, capsys, "lepinet", "unread")
    assert "TL16 scored" in out and "See RESULTS TL16." in out and "21 → lepinet · info" in out
    assert "nothing unread" in run(monkeypatch, capsys, "lepinet", "unread")
    assert "nothing unread" in run(monkeypatch, capsys, "21", "unread")  # not to yourself
    assert "nothing unread" in run(monkeypatch, capsys, "mt", "unread")  # not to others


def test_reply_goes_to_everyone_else_in_the_thread(monkeypatch, capsys):
    tid = run(monkeypatch, capsys, "21", "post", "--to", "lepinet,mt", "--kind", "request",
              "--subject", "Need logits", stdin="Where are V0BU's logits?").split()[0]
    run(monkeypatch, capsys, "lepinet", "unread")
    run(monkeypatch, capsys, "mt", "reply", "need-logits", "In data/ucloud_preds/c-v2s/.")
    for me in ("21", "lepinet"):
        out = run(monkeypatch, capsys, me, "unread")
        assert "In data/ucloud_preds/c-v2s/." in out and "mt → 21,lepinet · request" in out
    assert "Where are" in run(monkeypatch, capsys, "mt", "show", tid)


def test_owner_queue_lists_open_decisions(monkeypatch, capsys):
    tid = run(monkeypatch, capsys, "21", "post", "--to", "owner", "--kind", "decision",
              "--subject", "OT3 or OT5", "Which ships?").split()[0]
    run(monkeypatch, capsys, "21", "post", "--to", "lepinet", "--subject", "fyi", "x")
    assert run(monkeypatch, capsys, "21", "ls", "--open", "--kind", "decision").count("\n") == 1
    run(monkeypatch, capsys, "21", "done", tid)
    assert run(monkeypatch, capsys, "21", "ls", "--open", "--kind", "decision") == ""


def test_hook_delivers_once_then_is_a_stat(monkeypatch, capsys):
    run(monkeypatch, capsys, "21", "post", "--to", "lepinet", "--subject", "ping", "pong")
    out = json.loads(run(monkeypatch, capsys, "lepinet", "hook", "post-tool", stdin="{}"))
    ctx = out["hookSpecificOutput"]
    assert ctx["hookEventName"] == "PostToolUse" and "pong" in ctx["additionalContext"]
    assert run(monkeypatch, capsys, "lepinet", "hook", "post-tool", stdin="{}") == ""
    assert "nothing unread" in run(monkeypatch, capsys, "lepinet", "unread")


def test_posting_does_not_hide_messages_already_waiting(monkeypatch, capsys):
    run(monkeypatch, capsys, "mt", "post", "--to", "lepinet", "--subject", "first", "waiting")
    run(monkeypatch, capsys, "lepinet", "post", "--to", "21", "--subject", "own", "x")
    out = run(monkeypatch, capsys, "lepinet", "hook", "prompt", stdin="{}")
    assert "waiting" in json.loads(out)["hookSpecificOutput"]["additionalContext"]


def test_stop_hook_blocks_once_and_never_loops(monkeypatch, capsys):
    run(monkeypatch, capsys, "21", "post", "--to", "lepinet", "--subject", "late", "arrived late")
    out = json.loads(run(monkeypatch, capsys, "lepinet", "hook", "stop", stdin="{}"))
    assert out["decision"] == "block" and "arrived late" in out["reason"]
    run(monkeypatch, capsys, "21", "post", "--to", "lepinet", "--subject", "later", "x")
    assert run(monkeypatch, capsys, "lepinet", "hook", "stop", stdin='{"stop_hook_active": true}') == ""


def test_hook_spreads_a_flood_over_several_calls(monkeypatch, capsys):
    for k in range(6):
        run(monkeypatch, capsys, "21", "post", "--to", "lepinet", "--subject", f"m{k}", "y" * 1500)
    first = json.loads(run(monkeypatch, capsys, "lepinet", "hook", "post-tool", stdin="{}"))
    assert "more: run" in first["hookSpecificOutput"]["additionalContext"]
    seen = first["hookSpecificOutput"]["additionalContext"].count("[board ")
    while out := run(monkeypatch, capsys, "lepinet", "hook", "post-tool", stdin="{}"):
        seen += json.loads(out)["hookSpecificOutput"]["additionalContext"].count("[board ")
    assert seen == 6


def test_hook_without_a_name_or_a_board_does_nothing(monkeypatch, capsys):
    monkeypatch.delenv("BOARD_NAME", raising=False)
    monkeypatch.delenv("TMUX_PANE", raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
    board.main(["hook", "post-tool"])
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("pane,command,ok", [
    ("done.\n────\n❯ \n────\n  ⏵⏵ auto mode on", "claude", True),
    ("working\n❯ \n esc to interrupt", "claude", True),  # busy: the line is queued
    ("Which loader?\n❯ 1. shards (Recommended)\n  2. staged\nEnter to select · ↑/↓ to navigate", "claude", False),
    ("Do you want to proceed?\n❯ 1. Yes\n  2. No", "claude", False),
    ("done.\n❯ please also chec", "claude", False),  # the owner is typing
    ("done.\n❯\xa0[board] New message for you on the agent\n  board: run python3 /x/board.py unread", "claude", True),
    # ^ Claude Code's input suggestion repeats an earlier nudge: no one is typing
    ("done.\n\x1b[39m❯\xa0\x1b[2madd the sync_batchnorm flag and build the con…", "claude", True),  # a suggestion, dim
    ("done.\n\x1b[39m❯\xa0please also chec", "claude", False),  # typed, with colours captured
    ("Do you want to proceed?\n\x1b[39m❯\xa0\x1b[2m1. Yes\n  2. No", "claude", False),  # a dialog stays a dialog
    ("$ ", "bash", False),
])
def test_nudge_is_typed_only_where_it_cannot_answer_for_anyone(pane, command, ok):
    assert (board.nudge_verdict(pane, command) is None) is ok
