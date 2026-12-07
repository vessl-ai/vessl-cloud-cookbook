# Benchmarks — lean-agent-swarm-cpu

Measured on VESSL Cloud, one **CPU Only** workspace (3.5 vCPU, 14 GB memory limit), 2026-12-02, without a mounted volume (Step 1 now mounts Cluster storage at `/root`, so the toolchain and Mathlib cache land on that volume; timings there may differ).
Image: `pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel`. Tools: Lean `4.33.1` (installed by `bootstrap.sh` via elan), `vesslctl 2026.10.06-02`, bubblewrap `0.6.1`.

## Setup and gate (clean home directory, measured)

| Step | Result | Wall time |
|:---|:---|---:|
| `bash bootstrap.sh` (elan, Lean 4.33.1, formal-conjectures at the pinned commit, Mathlib cache) | exit 0 | 132 s |
| Disk used by the toolchain + Mathlib cache | 11 GB | — |
| `gate/verify.sh` on the example solution, run 1–3 (warm cache) | `VERDICT: PASS` ×3 | 17.5 s each |
| `gate/verify.sh` on the example's first-ever run (cold cache) | `VERDICT: PASS` | ~21 s |
| `gate/verify.sh` on a file containing `sorry` | `VERDICT: FAIL — banned token in source` | 0.03 s |

Compute is billed per hour while the workspace is running. Check the current rate for the CPU Only spec on [VESSL Cloud](https://cloud.vessl.ai). Model usage for the agent CLI you plug into `AGENT_CMD` is billed separately by your model provider and is usually the larger cost.

## Controller (end-to-end, following this README)

Following Steps 2–4 of the README from a clean home directory (clone from GitHub, `bootstrap.sh`, gate, `controller/cycle.py examples/tasks.json` with `MAX_EPOCHS=1`) and a deterministic test agent as `AGENT_CMD`:

| Check | Result |
|:---|:---|
| One epoch over the 4 example tasks | 7 worker runs, ends at `MAX_EPOCHS`, exit 0 |
| A correct candidate | gate `VERDICT: PASS`, copied to `attempts/add-comm/PASSED.lean`, task no longer scheduled |
| Candidates containing `sorry` | gate `VERDICT: FAIL` for all 6 |
| A quota error in the agent's output | `PAUSED.json` written, exit code 75, next run blocked until the file is removed |
| `AGENT_CMD` unset | exits with an explanatory message |

A deterministic test agent isolates what the recipe controls: setup, gating and scheduling. How many tasks your swarm solves, and what model usage costs, depend on the agent and model you plug in. The defaults are conservative (2 starting workers, a cap of 4); raise them as your telemetry allows.

## Field reference (same design, larger run)

The pattern this recipe packages was run on four CPU workspaces of the same shape with an earlier version of the controller. Across 7,656 finished worker runs, peak concurrency was 40–64 workers per node, the memory limit was touched 18 times and the launch limits cut the worker cap each time, and there were 0 out-of-memory kills. Those numbers describe that run, not what this recipe's defaults will reach; raise the worker cap only as your own telemetry allows.
