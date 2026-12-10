#!/usr/bin/env python3
"""Keep the cycle running; resume after a quota pause by probing, never by guessing.

Usage: ``python3 controller/supervisor.py examples/tasks.json``  (run it under tmux/nohup)

Loop: if ``PAUSED.json`` is an automatic pause (``manual: false``), send one tiny request through
``$AGENT_CMD`` every ``PROBE_INTERVAL`` seconds; when it completes without a quota/rate error the
pause file is deleted and the cycle restarts. A manual pause is never cleared here — fix the cause,
delete ``PAUSED.json``, and the supervisor continues. If the cycle exits for any reason other than
a pause or completion, it is restarted after ``INTERVAL`` seconds.

Environment: AGENT_CMD (required), PROBE_INTERVAL (default 3600 s), plus the cycle's own variables.
"""
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard  # noqa: E402

INTERVAL = 30
PROBE_INTERVAL = int(os.environ.get("PROBE_INTERVAL", "3600"))
PROBE_PROMPT = b"Reply with the single word OK."


def probe():
    """One minimal agent turn. True only if it exits 0 with no quota/rate error in its output."""
    out, err = guard.HOME / "quota-probe.out", guard.HOME / "quota-probe.err"
    try:
        with out.open("wb") as stdout, err.open("wb") as stderr:
            result = subprocess.run(["bash", "-c", guard.agent_cmd()], input=PROBE_PROMPT,
                                    stdout=stdout, stderr=stderr, timeout=180, cwd=guard.HOME)
    except subprocess.TimeoutExpired:
        return False
    kind, _ = guard.classify(out, err)
    return result.returncode == 0 and kind is None


def busy():
    """True if a cycle holds the lock or a pool is still running (a pool may outlive its cycle)."""
    with (guard.HOME / "cycle.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return subprocess.run(["pgrep", "-f", "controller/pool\\.py"], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    if not guard.agent_configured():
        print(guard.NO_AGENT_MESSAGE, file=sys.stderr)
        return 2
    guard.HOME.mkdir(parents=True, exist_ok=True)
    with (guard.HOME / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("supervisor already running")
            return 1
        last_probe = 0.0
        while True:
            hold = guard.paused()
            if hold and not hold.get("manual") and time.time() - last_probe >= PROBE_INTERVAL:
                last_probe = time.time()
                if probe():
                    print(f"probe succeeded; clearing pause ({hold.get('reason')})", flush=True)
                    guard.PAUSE.unlink(missing_ok=True)
                    hold = None
                else:
                    print("probe still blocked", flush=True)
            if hold:
                time.sleep(INTERVAL)
                continue
            if not busy():
                with (guard.HOME / "cycle.log").open("a") as log:
                    code = subprocess.run([sys.executable, str(Path(__file__).with_name("cycle.py")), sys.argv[1]],
                                          stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
                print(f"cycle exited with code {code}", flush=True)
                if code == 0:
                    return 0   # all solved or MAX_EPOCHS reached
            time.sleep(INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
