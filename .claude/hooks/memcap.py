"""PreToolUse hook (Bash): run every command under a soft address-space cap, `ulimit -S -v`, 16 GiB by default.

Why: systemd-oomd kills the cgroup under the owner's user service whose memory pressure stays above 50 % for 20 s, and
an agent's command runs inside the agent's tmux session, so a script that outgrows RAM takes the whole session down
(2026-10-21 three times, 2026-12-02 twice). A cgroup cap (systemd-run -p MemoryMax=) does not help: reclaim inside it is
still pressure. An address-space limit does: past it an allocation fails at once (MemoryError, ArrowMemoryError), no
memory is reclaimed, no pressure builds. Measured: the largest AMI merge (4.7 GB resident) and torch/timm imports
(4.0 GB virtual) run under 16 GiB.

Opt out for one command by writing `memcap-off` in it (for example as a trailing `# memcap-off` comment), e.g. a local
CUDA run, which reserves a large address space. The cap is soft, so a command may also raise it itself.
Set LEPINET_MEMCAP_GB to change the cap. The hook never decides permission; it only rewrites the command.

Since 2026-12-04 this is only the fallback. The cap comes from `.agents/memcap.sh` through BASH_ENV (set in
`.claude/settings.local.json`), because a rewritten command makes auto mode reject every Bash call once. When BASH_ENV
points at that file, or the command already starts with the cap, this hook does nothing."""
import json
import os
import sys

d = json.load(sys.stdin)
ti = d.get("tool_input") or {}
cmd = ti.get("command")
if (not isinstance(cmd, str) or "memcap-off" in cmd or cmd.lstrip().startswith("ulimit -S -v")
        or os.environ.get("BASH_ENV", "").endswith("/.agents/memcap.sh")):
    sys.exit(0)
kb = int(float(os.environ.get("LEPINET_MEMCAP_GB", "16")) * 1024 * 1024)
ti = dict(ti, command=f"ulimit -S -v {kb}\n{cmd}")
print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "updatedInput": ti}}))
