# ucloud/ — cluster job specs

One TOML per UCloud job, submitted with [`ucloud-api`](https://github.com/GuillaumeMougeot/ucloud-api)
(`ucloud q submit <spec>`). Only the live specs stay here: the shipped models (B8, P5) as templates
to clone, the I/O probe, and the TreeOfLife jobs. The ~300 specs of finished experiments are in
[`../archive/ucloud/`](../archive/ucloud/); copy one back here to re-run it (paths inside are
relative to `ucloud/`).

| file | what it is |
|---|---|
| `lepinet-B8*.toml`, `lepinet-P5*.toml` | train / eval / probe / probe-HO / open-set rules / abstention for the two shipped models. **Clone these; never hand-write a `run =` line** |
| `lepinet-ioprobe3.toml` | one-minute cold-read throughput probe: tells starvation from a hang |
| `lepinet-tol*.toml` | TreeOfLife plan, split, probe, I/O test and fetch (1-4 vCPU) |
| `lepinet-bt-a.toml`, `lepinet-bt-c.toml`, `setup-bt.sh` | C3 on Kim Bjerge's broad-taxon set, one B200 MIG slice each: his recipe retrained and the ToL trunk on test-time views (a), a frozen-trunk head (c); `dev/117`, staged folder synced to `/12347837/repos/broad_taxa` |
| `lepinet-ami-test.toml`, `setup-ami.sh` | the AMI ERDA order pipeline (dev/123, dev/124) on one B200: Kim's crops through a ToL release and the order head fit, then three throughput runs on 15,000 images each; staged folder `/data/au761367/benchmarks/ami_erda_job` (its run script holds the ERDA share id) synced to `/12347837/repos/ami_erda` |
| `lepinet-ami-full.toml` | the full 2024-2025 run of the same pipeline on the final ToL v2 release (owner GO 2026-12-01): order head refit, then every detection with both experts' probabilities, the nearest of Kim's crops and the embedding; 8 h cap; merge and the ERDA upload run locally |
| `lepinet-ami-retry.toml` | rerun of the 11 snapshots whose images returned 404 in lepinet-ami-full (paths rooted at the year under two older source shares; `dev/124` share_url fixed 2026-12-01) into out_retry; reads out_full's order head and Kim reference; 2 h cap |
| `lepinet-order-rawkim.toml` | Kim's crops through the untrained DINOv3 trunks (`dev/125`, one B200, cap 1 h; staged in the AMI job folder with the two weight files) for the order-head question (journal 2026-12-02) |
| `lepinet-tol-backoff.toml` | ToL v2 per-rank probabilities from stored embeddings (`dev/126`, one B200, cap 3 h): tol256 val and test (mt's dump, mounted read-only) and the 11 M AMI crops; GPU matrix work, no ERDA traffic |
| `lepinet-ami-raw.toml` | the second ERDA pass (owner GO 2026-12-02): every 2024-2025 detection again with the untrained DINOv3 ViT-L/16's features kept beside each part (`dev/124 run --raw-weights`), for the joined order head; one B200, cap 8 h, 16 download slots (`run_raw.sh` in the staged folder holds the share id) |
| `lepinet-tailmove.toml`, `setup-tailmove.sh`, `tailmove.sh`; `lepinet-rejectmove.toml`, `setup-rejectmove.sh`, `rejectmove.sh` | empty Global Lepidoptera's `global_lepi/images` of what the shards lack, by renames: the cut tail (38,316 species dropped before quality filtering, J1's open-set unknowns) to `global_lepi/cut_tail`, then the 720,072 quality-rejected images of kept species to `global_lepi/quality_rejected`; `images/` is then the quality-filtered set, which `global_lepi_shards-v1` holds byte for byte (2 vCPU) |
| `setup-lepinet.sh`, `setup-crawler.sh`, `setup.sh`, `setup-staged.sh`, `stage.py` | environment setup run inside the job |
| `budget_check.py` | the CPU budget guard (see below) |

## Rules, each learned by breaking it

- **Cost a CPU job before submitting it.** CPU core-hours are scarcer than GPU hours. Worst case =
  vCPU x `max_time`. Over 8 vCPU or 300 core-hours needs `# budget-approved: <who/when/why>` in the
  spec. `budget_check.py` enforces it as a pre-submit hook, a CI test and at runtime.
- **The queue only advances when a tick succeeds.** `auto_extend` and `--after` do nothing without
  one; cron runs it. Check it is *working*: `tail ~/.ucloud-tick.log`.
- **Read job logs, not job status.** A job reports SUCCESS while the script inside exits 1.
  `ucloud jobs logs` takes the spec file, not the job id.
- **A spec with `[setup] run` needs a `[sync]` block**: the generated script is stored in the synced folder.
- **Inside a job, `os.cpu_count()` says 256.** Size thread pools from `/sys/fs/cgroup/cpu.max`.
- **`/work` reads scale with the number of readers, so give image jobs 256 workers or stage.** Two
  training jobs at 256 workers read ~1,000 img/s each at once (V0, 2026-11-03); their evaluations at
  32 workers read 80-94 img/s, two hours for the test fold. Concurrent jobs collapsed throughput once
  (July), so watch the first epoch.
- **`ucloud files download` copies a folder's contents, not the folder**: give each folder its own
  destination, or same-named run folders inside merge and overwrite each other's `predictions.csv`.
- **Mount `flemming` for any self-training job**: the pseudo-label parquet reaches trap images
  through `../../flemming/images/`.
- **A submission that fails with "POST /api/files/upload failed with 502" is not transient while the
  backend is slow.** The `[sync]` step asks for upload sessions in batches of 64 files, under a ~5 s
  gateway limit. On 2026-11-05, with many jobs staging from `/work`, 64 files overran it on every
  retry while 16 passed in 1.4 s. The queue marks the job FAILED and does not retry it, so resubmit
  with a smaller batch (the `mt` session used a 16-file wrapper).
- **An 8-GPU job waits for a whole free node; 3- and 4-GPU jobs start at once.** Split large jobs
  into 4-GPU ones.
- **Single-GPU jobs are scheduled first, but they share a node's local disk.** On 2026-11-06, seven
  single-GPU Lepidoptera jobs failed with "No space left on device": each stages the 452 GB image
  set to the node's `/tmp`. Small datasets (Pl@ntNet, 0.9 min) run fine one per job; Lepidoptera runs
  go 4 per job, staged once.
- **Moving to Trash frees nothing.** `ucloud files rm` moves a folder to its drive's `Trash/`, which
  counts against the project's storage quota until it is emptied in the web interface (the CLI cannot
  empty it). The quota is shared by every member's drive and the `datasets` and `models` drives.
  `ucloud files du` and `ucloud files ncdu` read UCloud's storage index at once; it can lag recent
  writes by hours (`--walk` counts live). Delete nothing without the owner's yes (2026-11-20).
- **A multi-GPU job holds every GPU until its last run ends.** Put only runs of matching length in one
  job (owner, 2026-11-06): a 39 h run beside two 13.5 h ones idles two GPUs for 25 h.

Mounts: `/work/lepinet` is this repo (pushed by `[sync]`), `/work/global_lepi` and
`/work/flemming_helsing` come from the `datasets` drive (`/12383016/...`), read-only.
