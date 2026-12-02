#!/usr/bin/env python3
"""Run one batch ("pool") of agent workers with memory / pressure gating and failure breakers.

Usage: ``python3 controller/pool.py plan.json``

``plan.json`` is a list of ``{"name", "task", "prompt"}`` objects. For every job the pool creates
``$SWARM_HOME/attempts/<task>/<name>/`` (the worker's cwd), feeds ``prompt`` to ``$AGENT_CMD`` on
stdin, and writes ``stdout`` / ``stderr`` / events under ``$SWARM_HOME/results/pool-<utc>/``.

Resource gating (cgroup v2, with a /proc fallback when the cgroup files are missing): a new worker
starts only if memory, working set and PSI (pressure stall) are below the limits below. The
concurrency cap starts small, ramps up while the node is healthy, and halves on OOM kills or
rate-limit errors. The limits are conservative defaults for a 3.5 vCPU / 14 GB node; raise
``MAX_WORKERS`` on larger machines.

Stop conditions (all write ``PAUSED.json`` and exit 75 so the cycle stops instead of retrying):
* a worker's stdout events report an exhausted usage quota        -> auto pause (supervisor may probe)
* ``FAST_FAIL_STREAK`` consecutive workers fail within seconds    -> manual pause (needs an operator)

Environment: AGENT_CMD (required), MAX_WORKERS (default 4), START_WORKERS (default 2),
WORKER_TIMEOUT seconds (default 720).
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard  # noqa: E402

CGROUP = Path("/sys/fs/cgroup")
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "4"))
START_WORKERS = int(os.environ.get("START_WORKERS", "2"))
WORKER_TIMEOUT = int(os.environ.get("WORKER_TIMEOUT", "720"))
RAMP_SECONDS = 35
BACKOFF_SECONDS = 120
POLL_SECONDS = 2
# Start gates (fractions of the memory limit / PSI percentages).
START_MEMORY = 0.965
START_WORKING_SET = 0.83
START_PSI_MEMORY = 1.0     # memory PSI avg10 (%)
START_PSI_CPU = 32.0       # cpu PSI avg60 (%)
# Ramp-up requires a calmer node than starting does.
RAMP_WORKING_SET = 0.75
RAMP_PSI_MEMORY = 0.35
RAMP_PSI_CPU = 22.0


def _read(path):
    try:
        return Path(path).read_text()
    except OSError:
        return None


def _counters(text):
    """Parse 'key value' lines (memory.stat / memory.events)."""
    out = {}
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
            out[parts[0]] = int(parts[1])
    return out


def _meminfo():
    info = _counters((_read("/proc/meminfo") or "").replace(" kB", "").replace(":", ""))
    return {key: value * 1024 for key, value in info.items()}


def _pressure(kind, average):
    """PSI 'some' average (%) from the cgroup file, else /proc/pressure, else 0.0 (unknown)."""
    for path in (CGROUP / f"{kind}.pressure", Path("/proc/pressure") / kind):
        text = _read(path)
        if text:
            fields = dict(part.split("=") for part in text.splitlines()[0].split()[1:])
            return float(fields.get(average, 0.0))
    return 0.0


def memory_limit():
    """Memory limit in bytes: cgroup ``memory.max`` if numeric, else total RAM."""
    raw = (_read(CGROUP / "memory.max") or "max").strip()
    return int(raw) if raw.isdigit() else _meminfo().get("MemTotal", 1 << 34)


def load():
    """Current node load. Uses cgroup v2 counters; falls back to /proc/meminfo if they are absent."""
    current = _read(CGROUP / "memory.current")
    if current:
        raw = int(current)
        inactive = _counters(_read(CGROUP / "memory.stat")).get("inactive_file", 0)
        events = _counters(_read(CGROUP / "memory.events"))
    else:
        info = _meminfo()
        raw = info.get("MemTotal", 0) - info.get("MemAvailable", 0)
        inactive, events = 0, {}
    return {
        "memory": raw,
        "working_set": max(0, raw - inactive),
        "file_inactive": inactive,
        "oom_kill": events.get("oom_kill", 0),
        "max_events": events.get("max", 0),
        "memory_psi": _pressure("memory", "avg10"),
        "cpu_psi": _pressure("cpu", "avg60"),
    }


def _kill(process, sig):
    try:
        os.killpg(process.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    if not guard.agent_configured():
        print(guard.NO_AGENT_MESSAGE, file=sys.stderr)
        return 2
    jobs = json.loads(Path(sys.argv[1]).read_text())
    assert len({job["name"] for job in jobs}) == len(jobs), "job names must be unique"
    run = guard.HOME / "results" / ("pool-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    run.mkdir(parents=True)
    (run / "jobs.json").write_text(json.dumps(jobs, ensure_ascii=False, indent=2))
    guard.POINTER.parent.mkdir(parents=True, exist_ok=True)
    tmp = guard.POINTER.with_suffix(".tmp")
    tmp.write_text(str(run) + "\n")
    tmp.replace(guard.POINTER)

    def record(**values):
        with (run / "status.jsonl").open("a") as output:
            print(json.dumps({"utc": guard.utc_now(), **values}), file=output)

    limit = memory_limit()
    cap = min(START_WORKERS, MAX_WORKERS)
    active = {}   # name -> (process, stdout, stderr, started, deadline)
    index, peak, backoff, fast_fail_streak = 0, 0, 0.0, 0
    stop_reason = None
    baseline = load()
    oom_seen, max_seen = baseline["oom_kill"], baseline["max_events"]
    next_ramp = time.monotonic() + RAMP_SECONDS
    record(event="limits", jobs=len(jobs), max_workers=MAX_WORKERS, memory_limit=limit, **baseline)
    if guard.paused():
        record(event="paused-before-start", **guard.paused())
        return guard.EXIT_PAUSED

    try:
        while active or (index < len(jobs) and not stop_reason):
            now = time.monotonic()
            for name, (process, stdout, stderr, started, deadline) in list(active.items()):
                status = process.poll()
                if status is None:
                    if now > deadline:
                        _kill(process, signal.SIGTERM if now < deadline + 15 else signal.SIGKILL)
                    continue
                del active[name]
                # Quota / rate errors arrive as JSON events on stdout, not only on stderr.
                kind, message = guard.classify(stdout, stderr)
                if kind == "rate":
                    cap = max(2, cap // 2)
                    backoff = now + BACKOFF_SECONDS
                elapsed = now - started
                fast_fail_streak = fast_fail_streak + 1 if status != 0 and elapsed < guard.FAST_FAIL_SECONDS else 0
                record(task=name, event="finished", code=status, active=len(active), rate_limited=kind is not None,
                       quota=kind == "quota", seconds=round(elapsed, 1), bytes=stdout.stat().st_size)
                if kind == "quota" and not stop_reason:
                    stop_reason = "quota"
                    retry_at = guard.parse_retry_at(message)
                    pause = guard.write_pause("model usage quota exhausted", detail=message, manual=False)
                    pause["service_retry_at"] = retry_at.strftime("%FT%TZ") if retry_at else None
                    record(event="quota-exhausted", **pause)
                elif fast_fail_streak >= guard.FAST_FAIL_STREAK and not stop_reason:
                    stop_reason = "fast-failures"
                    record(event="systemic-failure", streak=fast_fail_streak, **guard.write_pause(
                        "consecutive fast worker failures", manual=True,
                        detail=f"{fast_fail_streak} workers exited non-zero within {guard.FAST_FAIL_SECONDS}s; "
                               f"last={name} code={status}"))

            usage = load()
            if usage["oom_kill"] > oom_seen:
                oom_seen = usage["oom_kill"]
                cap = max(1, cap // 2)
                backoff = now + BACKOFF_SECONDS
                record(event="memory-pressure", active=len(active), target=cap, **usage)
            if usage["max_events"] > max_seen:
                max_seen = usage["max_events"]
                cap = max(1, min(cap - 1, len(active)))
                backoff = max(backoff, now + 30)
                record(event="memory-limit-pressure", active=len(active), target=cap, **usage)
            if now >= next_ramp:
                if usage["memory_psi"] > START_PSI_MEMORY or usage["cpu_psi"] > START_PSI_CPU:
                    if len(active) <= cap:
                        cap = max(1, min(cap - 1, len(active)))
                elif (usage["working_set"] < limit * RAMP_WORKING_SET and usage["memory_psi"] < RAMP_PSI_MEMORY
                      and usage["cpu_psi"] < RAMP_PSI_CPU and len(active) >= cap and now >= backoff):
                    cap = min(MAX_WORKERS, cap + 1)
                next_ramp = now + RAMP_SECONDS
                record(event="sample", active=len(active), peak=peak, target=cap, **usage)

            if (index < len(jobs) and not stop_reason and len(active) < cap and now >= backoff
                    and usage["memory"] < limit * START_MEMORY and usage["working_set"] < limit * START_WORKING_SET
                    and usage["memory_psi"] < START_PSI_MEMORY and usage["cpu_psi"] < START_PSI_CPU):
                job = jobs[index]
                index += 1
                name = job["name"]
                workdir = guard.HOME / "attempts" / job["task"] / name
                workdir.mkdir(parents=True, exist_ok=True)
                brief = run / f"{name}.md"
                brief.write_text(job["prompt"])
                stdout, stderr = run / f"{name}.out", run / f"{name}.err"
                env = dict(os.environ, SWARM_HOME=str(guard.HOME), LEAN_PROJECT=str(guard.LEAN_PROJECT),
                           GATE_DIR=str(guard.GATE_DIR), TASK_ID=job["task"], WORKER_NAME=name)
                env["PATH"] = str(Path.home() / ".elan" / "bin") + os.pathsep + env.get("PATH", "")
                with brief.open("rb") as inp, stdout.open("wb") as out, stderr.open("wb") as err:
                    process = subprocess.Popen(["bash", "-c", guard.agent_cmd()], stdin=inp, stdout=out,
                                               stderr=err, cwd=workdir, env=env, start_new_session=True)
                started = time.monotonic()
                active[name] = (process, stdout, stderr, started, started + WORKER_TIMEOUT)
                peak = max(peak, len(active))
                record(task=name, event="started", active=len(active), target=cap, **usage)
            time.sleep(POLL_SECONDS)
    finally:
        for process, *_ in active.values():   # Ctrl-C / crash: do not leave orphan agents behind
            _kill(process, signal.SIGKILL)
    record(event="workers-ended", active=0, peak=peak, stopped=stop_reason, unstarted=len(jobs) - index)
    return guard.EXIT_PAUSED if stop_reason else 0


if __name__ == "__main__":
    sys.exit(main())
