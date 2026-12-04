---
name: ucloud-submit
description: Use before submitting, chaining or resizing any UCloud job in lepinet (ucloud q submit, ucloud jobs create, a new or edited spec in ucloud/). Costs the job, checks the CPU budget, queues evaluations, confirms the queue advances, and reads the result correctly.
---

# Submitting a UCloud job

The rules, each with the incident that taught it, are in `ucloud/README.md`; the invariants in
`AGENTS.md` section 3. This is the order to apply them in.

1. **Start from a spec, never a blank file.** Clone the nearest spec in `ucloud/`, or copy one back
   from `archive/ucloud/`. Never hand-write a `run =` line. A spec with `[setup] run` needs `[sync]`.
2. **Size the job from a measurement, not "headroom".**
   - GPU: put only runs of matching length in one job. Lepidoptera runs go 4 per 4-GPU job, because
     single-GPU jobs fill a node's disk. 8-GPU jobs wait for a whole node.
   - CPU: size from a measured profile; network- or IO-bound work gets 1-2 vCPU. Pin thread pools
     to the cgroup quota (`effective_cpus()` in `dev/082_tol_crawler.py`).
3. **Cost it.** The worst case is GPUs or vCPUs x `max_time`, or `hours` without `auto_extend`.
   Run `python3 ucloud/budget_check.py ucloud/<spec>.toml`. Over 8 vCPU or 300 core-hours, the spec
   needs `# budget-approved: <who/when/why>`, and only the owner grants it.
4. **Tell the owner the number** before submitting anything not already approved: the job, its
   worst-case B200-hours or core-hours, and why.
5. **Submit, and chain the evaluation:** `ucloud q submit ucloud/<spec>.toml --name NAME`, then the
   eval with `--after NAME`. Do not keep watching it; say when to check back.
6. **Confirm the queue advances:** `ucloud q tick; echo $?` prints nothing and 0 when it works.
   Without a working tick, `--after` and `auto_extend` do nothing. If it fails, the owner runs
   `ucloud login`.
7. **Record it now:** a `PLAN.md` section 2 row (job id, cap, expected cost) and, for a new
   experiment ID, a `RESULTS.md` section 2 row (skill `record-result`).
8. **When it ends, read the log, not the status:** `ucloud q logs NAME` or `ucloud jobs logs
   ucloud/<spec>.toml`. A job reports SUCCESS while its script exits 1. Then use `record-result`.
