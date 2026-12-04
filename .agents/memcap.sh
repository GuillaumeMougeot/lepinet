# Soft address-space cap (`ulimit -S -v`, 16 GiB) for every non-interactive bash an agent starts.
#
# Why: systemd-oomd kills the owner's tmux sessions under memory pressure, and a cgroup cap does not
# help; past an address-space limit an allocation fails at once instead (CLAUDE.md section 3; the
# measurements are in .claude/hooks/memcap.py's docstring).
#
# Enabled through BASH_ENV, which bash reads before running a `bash -c` command, so the command
# itself is never rewritten (rewriting it made Claude Code's auto mode bounce every Bash call):
#   Claude Code: "env": {"BASH_ENV": "<absolute path of this file>"} in .claude/settings.local.json
#   any other agent: export BASH_ENV=<absolute path of this file> in the shell that starts it
#
# Applied once per process tree: children inherit the limit, so a command that raised it
# (`ulimit -S -v unlimited`) keeps the raise in the scripts it starts.
# Opt out for one command by writing `memcap-off` in it (a local CUDA run needs it).
# LEPINET_MEMCAP_GB (an integer) changes the cap.
if [ -z "${LEPINET_MEMCAP_SET:-}" ]; then
    export LEPINET_MEMCAP_SET=1
    case "${BASH_EXECUTION_STRING:-}" in
        *memcap-off*) ;;
        *) ulimit -S -v $(( ${LEPINET_MEMCAP_GB:-16} * 1048576 )) 2>/dev/null ;;
    esac
fi
