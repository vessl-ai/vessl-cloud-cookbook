# Lean agent swarm on a single VESSL Cloud CPU workspace

Run a swarm of research agents that attack [Lean 4](https://lean-lang.org) problems on **one CPU workspace** — no GPU. Each agent writes a Lean proof; the **Lean kernel is the judge**: a candidate counts only if the gate prints `VERDICT: PASS` (no `sorry` / `axiom` / `native_decide`, `#print axioms` limited to `propext`, `Classical.choice`, `Quot.sound`, optional `leanchecker` kernel replay). The controller keeps many agents running within the node's memory and CPU-pressure limits, stops cleanly when your model quota runs out, and resumes where it left off.

| Resource spec | Image | What runs | Model usage |
|---------------|-------|-----------|-------------|
| CPU Only, 3.5 vCPU / 14 GB | `pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel` (measured; other images were not tested, see Step 1) | Lean 4 + Mathlib checks, a few concurrent agent processes | Billed separately by your model provider |

> Measured on a VESSL Cloud CPU Only workspace: setup in 132 s, a gate run in about 18 s — see [`benchmarks.md`](./benchmarks.md). The controller defaults are conservative starting points, not tuned numbers.

## What this recipe is

- **`bootstrap.sh`** — installs elan and Lean `v4.33.1`, checks out [google-deepmind/formal-conjectures](https://github.com/google-deepmind/formal-conjectures) at a pinned commit (`FC_COMMIT`, default `9097e2f`, the same pin lefttosolve.com uses), fetches the prebuilt Mathlib cache, installs `bubblewrap` if available.
- **`gate/`** — `verify.sh` (final gate), `lean_check.sh` (fast iteration), `PROTOCOL.md` (rules handed to agents). Adapted from Apache-2.0 tooling by the same author; see `gate/NOTICE`.
- **`controller/`** — a small pool + cycle + guard:
  - `pool.py` runs one batch of workers with cgroup v2 memory / PSI gating (falls back to `/proc` when cgroup files are missing).
  - `cycle.py` runs epochs over a task manifest, gates every produced `Solution.lean`, and feeds earlier notes forward as unverified leads.
  - `guard.py` detects quota errors in the agent's **stdout JSON events** and owns `PAUSED.json`.
  - `supervisor.py` restarts the cycle and resumes after a quota pause using a one-line probe.
- **`examples/`** — a manifest of four toy Mathlib lemmas and one `Solution.lean` that passes the gate.

The recipe is **harness-agnostic**: you bring the agent CLI. The controller only needs a shell command (`AGENT_CMD`) that reads a prompt on stdin and does the work non-interactively.

This recipe departs from the standard template: there is no notebook, `batch-job/`, `requirements.txt` or dataset, because it is a CLI workflow on a CPU workspace, the controller uses only the Python standard library, and the gate and controller take the place of those parts.

## Prerequisites

- A VESSL Cloud account with credits.
- `vesslctl` installed and authenticated (`vesslctl auth status`). The active org and team determine where the workspace is billed; override per command with `--org` / `--team`.
- An SSH key registered with VESSL Cloud (`vesslctl ssh-key list`, or `vesslctl ssh-key add`). It must be attached when the workspace is created.
- An agent CLI of your choice with a **non-interactive, `exec`-style mode** that takes the prompt on stdin, can run shell commands, and exits when done. Install and authenticate it on the workspace yourself.
- Python >= 3.8 on the node (the controller uses only the standard library).

## Step 1: Create the CPU workspace

Find the slugs you need, then create the workspace:

```bash
vesslctl resource-spec list     # pick a "CPU Only" spec (3.5 vCPU, listed as 13.0 GiB)
vesslctl cluster list
vesslctl ssh-key list
vesslctl volume list --type cluster   # a Cluster storage volume in the same cluster, mounted at /root below

git clone https://github.com/vessl-ai/vessl-cloud-cookbook.git   # on your laptop, for init.sh
cd vessl-cloud-cookbook/lean-agent-swarm-cpu

vesslctl workspace create \
  --name lean-swarm \
  --cluster <cluster-slug> \
  --resource-spec <cpu-only-spec-slug> \
  --image pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel \
  --init-script "$(cat init.sh)" \
  --cluster-volume <cluster-volume-slug>:/root \
  --ssh-key <ssh-key-slug>
```

The image provides Python 3, and [`init.sh`](./init.sh) installs and starts `sshd` plus `git`, `curl` and `zstd` on every start. Other images were not tested; they need Python 3 and may need different packages.

No Cluster storage volume yet? Find a Cluster storage with `vesslctl storage list` (TYPE `cluster-storage`) and create one with `vesslctl volume create --name lean-swarm --storage <cluster-storage-slug> --teams <team>`.

Mounting Cluster storage at `/root` keeps the Lean toolchain, the Mathlib cache (about 11 GB) and every result under `$SWARM_HOME` across pauses; without a mounted volume, pausing the workspace deletes them. The measurements in [`benchmarks.md`](./benchmarks.md) were taken without a mounted volume. You can also mount an Object storage volume (`--object-volume <volume-slug>:/shared`) for copies — see [Keep results off the node](#keep-results-off-the-node).

## Step 2: SSH in and bootstrap

```bash
vesslctl workspace list
vesslctl workspace ssh <workspace-slug>

# on the workspace
git clone https://github.com/vessl-ai/vessl-cloud-cookbook.git
cd vessl-cloud-cookbook/lean-agent-swarm-cpu
bash bootstrap.sh
```

`bootstrap.sh` puts everything under `$SWARM_HOME` (default `~/lean-agent-swarm`). It is idempotent. Override `LEAN_VERSION`, `FC_COMMIT`, or `ELAN_SHA256` (verifies the elan download) via environment variables; see the header of the script. The first `lake exe cache get` downloads several GB of prebuilt Mathlib objects — it is the slowest step.

## Step 3: Run the gate on an example

```bash
export PATH="$HOME/.elan/bin:$PATH"
bash gate/verify.sh examples/challenges/add_comm.lean toy_add_comm examples/solutions/add_comm.lean
# ... last line:  VERDICT: PASS — toy_add_comm proved; standard axioms only; kernel replay ok
```

A solution is a single file that defines `FrontierAttempt.solution` with exactly the type of the target declaration. The gate checks, in order: banned tokens, compilation without `sorry`, the type matches the untouched target, the axiom report, and (if the `leanchecker` binary exists; control with `LEANCHECKER=auto|1|0`) a kernel replay. Use `gate/lean_check.sh <file>` for fast iteration — it allows `sorry`; it is not the gate.

## Step 4: Run the controller on the example manifest

Configure your agent, then run a bounded cycle:

```bash
export AGENT_CMD='my-agent-cli exec --json -'   # reads the prompt on stdin; yours will differ
export MAX_EPOCHS=1
python3 controller/cycle.py examples/tasks.json
```

If `AGENT_CMD` is unset, the controller exits with an error that explains this. Workers inherit `SWARM_HOME`, `LEAN_PROJECT`, `GATE_DIR`, `TASK_ID`, and `WORKER_NAME`, and run with `attempts/<task>/<worker>/` as their working directory. Wrap `AGENT_CMD` with `bwrap` or your agent's own sandbox if you want isolation.

Outputs under `$SWARM_HOME`:

| Path | Meaning |
|------|---------|
| `attempts/<task>/<worker>/Solution.lean`, `NOTES.md` | each worker's candidate and notes |
| `attempts/<task>/PASSED.lean` | a candidate that **passed the gate** — the only result that counts |
| `results/pool-<utc>/status.jsonl` | per-worker start/finish events and resource samples |
| `history.jsonl` | cycle-level events (epochs, gate verdicts, pauses) |
| `PAUSED.json` | present when the controller has stopped itself |

Epochs repeat until every task is solved or `MAX_EPOCHS` is reached (default 3; `0` = unlimited). Solved tasks are no longer scheduled. To run a manifest of your own, add tasks with a `challenge` file (a standalone `.lean` statement, path relative to the manifest) or a `module` of the checked-out `formal-conjectures`.

## Launch limits and quota stop

The pool starts a worker only when all of these hold (limits are constants at the top of `controller/pool.py`):

- memory < 96.5 % and working set (memory minus inactive file cache) < 83 % of the cgroup limit;
- memory PSI avg10 < 1 % and CPU PSI avg60 < 32 %.

The concurrency cap starts at `START_WORKERS` (2), grows by one while the node is calm, up to `MAX_WORKERS` (4), and shrinks on OOM kills, memory-limit events, or rate-limit errors. Without cgroup v2 files the pool reads `/proc/meminfo` and `/proc/pressure`, or treats pressure as 0 if those are missing. Each worker has a hard `WORKER_TIMEOUT` (720 s).

Stop conditions — each writes `PAUSED.json` and exits with code 75:

- **Quota exhausted.** `guard.py` scans the agent's *stdout JSON events* (`error` / `*fail*` events) and stderr for quota wording. Add your provider's wording with `QUOTA_REGEX`. This is an automatic pause (`"manual": false`).
- **Fast-failure breaker.** 12 consecutive workers exiting non-zero within 90 s means something systemic (auth, network, a bad `AGENT_CMD`). Manual pause.
- **Empty-epoch breaker.** 3 consecutive epochs with zero successful workers. Manual pause.

Transient rate limits (HTTP 429 and similar) do not stop the run; they halve the concurrency cap and back off for 120 s.

## Resume after a pause

Read `PAUSED.json` first (`reason`, `detail`, `manual`).

- **Automatic pause (quota):** run the supervisor under `tmux`/`nohup`. It sends one tiny probe through `AGENT_CMD` every `PROBE_INTERVAL` seconds (default 3600), clears the pause when the probe succeeds, and restarts the cycle:
  ```bash
  tmux new -d -s swarm 'python3 controller/supervisor.py examples/tasks.json'
  ```
- **Manual pause:** fix the cause, then `rm $SWARM_HOME/PAUSED.json` and start `cycle.py` (or the supervisor) again.

On restart the cycle uses **base-run rewind**: next-epoch leads come only from a pool that had successful workers, so a quota-stopped batch is never used as the base. Epoch numbers and solved tasks persist in `history.jsonl` and `attempts/`.

## Keep results off the node

The workspace disk is **ephemeral**: pausing or terminating the workspace deletes everything outside a mounted volume, including every `PASSED.lean`. With the Cluster storage volume from Step 1 mounted at `/root`, `$SWARM_HOME` (`~/lean-agent-swarm`) already lives on that volume. If you skipped it, keep `$SWARM_HOME` on Cluster storage or an Object storage volume some other way. Either way, keep a copy off the node too, for example from your laptop:

```bash
# <ssh-host> is the host entry your SSH config / `vesslctl workspace ssh` resolves for the workspace
rsync -az --exclude formal-conjectures <ssh-host>:lean-agent-swarm/ ./swarm-results/
```

or from inside the workspace to a mounted Object storage volume, every few minutes:

```bash
while true; do
  rsync -a --exclude formal-conjectures ~/lean-agent-swarm/ /shared/lean-agent-swarm/
  sleep 300
done
```

## Cost

- **Compute** is billed per node-hour while the workspace is running — check the current rate for the CPU Only spec on [VESSL Cloud](https://cloud.vessl.ai). Pause or terminate the workspace when the run is done (`vesslctl workspace pause <slug>` / `terminate <slug>`).
- **Model usage** is billed separately by your model provider, and is usually the larger cost. `MAX_EPOCHS`, `workers_per_task`, and `MAX_WORKERS` bound it.

## Known limitations

- [`benchmarks.md`](./benchmarks.md) measures setup, the gate and an end-to-end controller cycle. Solve rates and model costs depend on the agent and model you plug into `AGENT_CMD`; the field reference there shows the same design with real agents at larger scale. The default limits are conservative, not tuned for 3.5 vCPU / 14 GB.
- The gate is only as strong as its checks: it accepts proofs that depend only on the three standard axioms and compile without banned tokens; it does not judge whether a formal statement faithfully captures the informal problem. Read `NOTES.md` for any formalization-artefact reports.
- `verify.sh` runs after each epoch, not as workers finish, so a solved task can still receive workers for the rest of that epoch.
- Gate scripts assume Linux with `timeout` and elan.

## Further reading

- [`RESULTS.md`](./RESULTS.md) — what a larger swarm built on this pattern proved on lefttosolve.com
- [`benchmarks.md`](./benchmarks.md) — measured setup and gate timings
- [VESSL Cloud docs](https://docs.cloud.vessl.ai)
- [Lean 4](https://lean-lang.org) and [Mathlib](https://github.com/leanprover-community/mathlib4)
- [formal-conjectures](https://github.com/google-deepmind/formal-conjectures)
