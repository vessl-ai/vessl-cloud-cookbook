#!/usr/bin/env python3
"""Run research epochs over a manifest of Lean tasks; the Lean kernel (gate/verify.sh) is the judge.

Usage: ``python3 controller/cycle.py examples/tasks.json``

Each epoch: build a plan (``workers_per_task`` workers per unsolved task, each with a different
strategy "mode" and, when available, an unverified lead from an earlier worker's notes), run it
with ``pool.py``, then replay every ``Solution.lean`` a worker produced through the gate. A PASS is
copied to ``attempts/<task>/PASSED.lean`` and the task is no longer scheduled.

Manifest::

    {"workers_per_task": 2,
     "tasks": [{"id": "add-comm", "challenge": "challenges/add_comm.lean", "decl": "toy_add_comm"}]}

``challenge`` (path relative to the manifest) or ``module`` (a Lean module of LEAN_PROJECT) names the
statement; ``decl`` is the target declaration.

Robustness (the parts that were fixed after real overnight runs):
* pool exit 75 (quota / systemic failure) stops the cycle; ``PAUSED.json`` records why;
* ``EMPTY_EPOCH_LIMIT`` consecutive epochs with zero successful workers -> manual pause;
* **base-run rewind**: the next epoch's leads come only from a pool that had successful workers, so a
  failed (e.g. quota-stopped) batch never becomes the base;
* a lock prevents two controllers on one SWARM_HOME.

Environment: AGENT_CMD (required), MAX_EPOCHS (default 3, 0 = unlimited), EPOCH_COOLDOWN seconds
after a weak epoch (default 120), LEAN_TIMEOUT (gate, default 1800).
"""
import fcntl
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard  # noqa: E402

EMPTY_EPOCH_LIMIT = 3
MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", "3"))
EPOCH_COOLDOWN = int(os.environ.get("EPOCH_COOLDOWN", "120"))
LEAN_TIMEOUT = int(os.environ.get("LEAN_TIMEOUT", "1800"))

MODES = (
    "Prove it directly: search Mathlib for the closest existing lemma (rg, exact?, apply?) and adapt it.",
    "Prove it by structured induction or case analysis, building small helper lemmas first.",
    "Try automation first (simp, omega, norm_num, positivity, decide, aesop), then repair what is left by hand.",
    "Take a reviewer role: re-derive the leading idea from the lead below, find where it breaks, and fix it.",
)

PREAMBLE = """You are an independent Lean 4 proof agent. Work only in your current directory.
Read {protocol} for the rules. Prove the target below exactly as stated, as a single self-contained file
`Solution.lean` containing `theorem solution` inside `namespace FrontierAttempt`.
Iterate with `{gate}/lean_check.sh Solution.lean`. The final check is
`{gate}/verify.sh {target} {decl} Solution.lean`, which must print `VERDICT: PASS`.
Before stopping, write NOTES.md (what you tried, where it broke, what next). Do not publish anything.
No sorry, axiom, native_decide, or metaprogramming."""


def load_manifest(path):
    path = Path(path).resolve()
    spec = json.loads(path.read_text())
    tasks = {}
    for task in spec["tasks"]:
        challenge = (path.parent / task["challenge"]).resolve() if "challenge" in task else None
        assert challenge or "module" in task, f"task {task['id']}: needs 'challenge' or 'module'"
        tasks[task["id"]] = {**task, "target": str(challenge) if challenge else task["module"],
                             "text": challenge.read_text() if challenge else ""}
    return tasks, int(spec.get("workers_per_task", 2))


def solved(task_id):
    return (guard.HOME / "attempts" / task_id / "PASSED.lean").is_file()


def reports(run):
    """{job name: notes} for successful workers of a pool run (NOTES.md, else the tail of stdout)."""
    if not run or not run.exists():
        return {}
    try:
        job_task = {job["name"]: job["task"] for job in json.loads((run / "jobs.json").read_text())}
    except (OSError, ValueError):
        return {}
    out = {}
    for row in guard.rows(run / "status.jsonl"):
        name = row.get("task")
        if row.get("event") != "finished" or row.get("code") != 0 or name not in job_task:
            continue
        notes = guard.HOME / "attempts" / job_task[name] / name / "NOTES.md"
        try:
            text = notes.read_text(errors="replace") if notes.is_file() else (run / f"{name}.out").read_text(errors="replace")[-1500:]
        except OSError:
            continue
        if text.strip():
            out[name] = text
    return out


def task_of(name):
    return name.rsplit("-e", 1)[0]


def build_queue(tasks, per_task, epoch, base_reports):
    """One job per (unsolved task, worker slot); leads from earlier notes are marked unverified."""
    queue = []
    for task_id, task in tasks.items():
        if solved(task_id):
            continue
        prior = [(k, v) for k, v in base_reports.items() if task_of(k) == task_id]
        for index in range(per_task):
            slot = index + epoch * per_task
            prompt = PREAMBLE.format(protocol=guard.GATE_DIR / "PROTOCOL.md", gate=guard.GATE_DIR,
                                     target=task["target"], decl=task["decl"])
            prompt += f"\n\nTask `{task_id}`, target declaration `{task['decl']}`."
            if task["text"]:
                prompt += f"\nChallenge file ({task['target']}):\n```lean\n{task['text']}```"
            else:
                prompt += f"\nThe statement lives in module {task['module']} of {guard.LEAN_PROJECT}; import it."
            prompt += f"\nStrategy for this worker: {MODES[slot % len(MODES)]}"
            if prior:
                name, note = prior[slot % len(prior)]
                prompt += f"\n\nA previous worker ({name}) left this note. It is an unverified lead:\n{note[:1500]}"
            queue.append({"name": f"{task_id}-e{epoch:04d}-{index:02d}", "task": task_id, "prompt": prompt})
    return queue


def gate(task, job_name):
    """Run the gate on a worker's Solution.lean. Returns (passed, verdict line) or None if no file."""
    solution = guard.HOME / "attempts" / task["id"] / job_name / "Solution.lean"
    if not solution.is_file():
        return None
    env = dict(os.environ, SWARM_HOME=str(guard.HOME), LEAN_PROJECT=str(guard.LEAN_PROJECT))
    try:
        result = subprocess.run([str(guard.GATE_DIR / "verify.sh"), task["target"], task["decl"], str(solution)],
                                capture_output=True, text=True, timeout=LEAN_TIMEOUT * 4 + 60, env=env)
        lines = [line for line in result.stdout.splitlines() if line.startswith("VERDICT:")]
        verdict = lines[-1] if lines else "VERDICT: FAIL — no verdict printed"
    except subprocess.TimeoutExpired:
        verdict = "VERDICT: FAIL — gate timeout"
    if verdict.startswith("VERDICT: PASS"):
        shutil.copyfile(solution, solution.parent.parent / "PASSED.lean")
        return True, verdict
    return False, verdict


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    if not guard.agent_configured():
        print(guard.NO_AGENT_MESSAGE, file=sys.stderr)
        return 2
    tasks, per_task = load_manifest(sys.argv[1])
    guard.HOME.mkdir(parents=True, exist_ok=True)
    with (guard.HOME / "cycle.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another cycle already holds the lock", file=sys.stderr)
            return 1
        epoch = 1 + max((row.get("epoch", 0) for row in guard.rows(guard.HISTORY)), default=0)
        run = Path(guard.POINTER.read_text().strip()) if guard.POINTER.exists() else None
        if run and not reports(run):
            # The pointer may name a failed batch (e.g. after a quota stop): rewind to the last one with reports.
            for candidate in sorted((guard.HOME / "results").glob("pool-*"), reverse=True)[:400]:
                if reports(candidate):
                    guard.append_history("base-rewound", skipped=str(run), base=str(candidate))
                    run = candidate
                    break
        empty_epochs, ran = 0, 0
        for epoch in itertools.count(epoch):
            hold = guard.paused()
            if hold:
                guard.append_history("paused", epoch=epoch, reason=hold.get("reason"), manual=hold.get("manual"))
                print(f"paused: {hold.get('reason')} (see {guard.PAUSE})", file=sys.stderr)
                return guard.EXIT_PAUSED
            if all(solved(t) for t in tasks):
                guard.append_history("all-solved", epoch=epoch)
                print("all tasks solved")
                return 0
            if MAX_EPOCHS and ran >= MAX_EPOCHS:
                guard.append_history("max-epochs", epoch=epoch)
                print(f"stopped after MAX_EPOCHS={MAX_EPOCHS}")
                return 0
            ran += 1
            queue = build_queue(tasks, per_task, epoch, reports(run))
            plan = guard.HOME / "plans" / f"epoch-{epoch:04d}.json"
            plan.parent.mkdir(parents=True, exist_ok=True)
            plan.write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n")
            guard.append_history("epoch-start", epoch=epoch, plan=str(plan), jobs=len(queue), base=str(run) if run else "")
            result = subprocess.run([sys.executable, str(Path(__file__).with_name("pool.py")), str(plan)])
            latest = Path(guard.POINTER.read_text().strip())
            finishes = [r for r in guard.rows(latest / "status.jsonl") if r.get("event") == "finished"]
            guard.append_history("epoch-workers-ended", epoch=epoch, path=str(latest), code=result.returncode,
                                 exits=dict(Counter(str(x["code"]) for x in finishes)))
            # The kernel decides: replay every produced Solution.lean, successful worker or not.
            for job in queue:
                task = tasks[job["task"]]
                if solved(task["id"]):
                    continue
                outcome = gate(task, job["name"])
                if outcome:
                    guard.append_history("gate", epoch=epoch, job=job["name"], passed=outcome[0], verdict=outcome[1])
                    print(f"{job['name']}: {outcome[1]}")
            if result.returncode == guard.EXIT_PAUSED:
                guard.append_history("paused", epoch=epoch, path=str(latest), reason="pool stopped (quota or systemic failure)")
                return guard.EXIT_PAUSED
            successes = sum(x["code"] == 0 for x in finishes)
            if successes:
                run, empty_epochs = latest, 0     # only a batch with real reports becomes the next base
            else:
                empty_epochs += 1
                guard.append_history("empty-epoch", epoch=epoch, path=str(latest), streak=empty_epochs)
                if empty_epochs >= EMPTY_EPOCH_LIMIT:
                    guard.write_pause("no successful workers in consecutive epochs", manual=True,
                                      detail=f"{empty_epochs} epochs, last {latest}")
                    guard.append_history("paused", epoch=epoch, reason="empty epochs", streak=empty_epochs)
                    return guard.EXIT_PAUSED
            if result.returncode or successes < (3 * len(queue) + 4) // 5:
                time.sleep(EPOCH_COOLDOWN)


if __name__ == "__main__":
    sys.exit(main())
