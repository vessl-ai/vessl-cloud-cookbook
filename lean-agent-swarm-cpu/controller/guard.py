"""Shared settings, the pause file, and quota / systemic-failure detection.

Why this exists: model providers report an exhausted usage quota *inside the agent's stdout event
stream* (a JSON line such as ``{"type": "error", "message": "... usage limit ..."}``), often with a
zero or non-zero exit code that looks like any other failure. A pool that only watches stderr keeps
launching workers that die in seconds and burns the whole night. The helpers here:

* ``classify`` scans a finished worker's stdout JSON events (and stderr) for quota / rate-limit text;
* ``write_pause`` / ``paused`` implement ``$SWARM_HOME/PAUSED.json``, the stop-everything switch.

Pause file format: ``{"utc", "reason", "until" (ISO-8601 or null), "manual" (bool), "detail"}``.

* ``manual: true``  -> nobody restarts until an operator deletes the file.
* ``manual: false`` -> ``supervisor.py`` may clear it after a successful one-line probe request.

Environment:
    SWARM_HOME   working root (default ``~/lean-agent-swarm``)
    AGENT_CMD    shell command that reads the task prompt on stdin and does the work (see README)
    QUOTA_REGEX  optional extra regex treated as a hard quota error for your provider's wording
"""
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

HOME = Path(os.environ.get("SWARM_HOME", Path.home() / "lean-agent-swarm")).expanduser()
RECIPE = Path(__file__).resolve().parent.parent
GATE_DIR = Path(os.environ.get("GATE_DIR", RECIPE / "gate"))
LEAN_PROJECT = Path(os.environ.get("LEAN_PROJECT", HOME / "formal-conjectures"))
PAUSE = HOME / "PAUSED.json"
POINTER = HOME / "current-run"          # path of the latest pool run directory
HISTORY = HOME / "history.jsonl"        # cycle-level event log
EXIT_PAUSED = 75                        # EX_TEMPFAIL: the caller must stop, not retry

NO_AGENT_MESSAGE = (
    "AGENT_CMD is not set. Set it to a shell command that reads the task prompt on stdin and runs "
    "your agent non-interactively, e.g.  export AGENT_CMD='my-agent exec --json -'  (see README)."
)
# Used when AGENT_CMD is unset: fails loudly instead of silently doing nothing.
DEFAULT_AGENT_CMD = "echo '" + NO_AGENT_MESSAGE.replace("'", "") + "' >&2; exit 2"


def agent_cmd():
    """The configured agent command line (a shell string)."""
    return os.environ.get("AGENT_CMD") or DEFAULT_AGENT_CMD


def agent_configured():
    return bool(os.environ.get("AGENT_CMD"))


_HARD = r"usage limit|hit your .{0,20}limit|purchase more credits|quota (?:exceeded|exhausted)|insufficient_quota|credit balance"
HARD_QUOTA = re.compile(_HARD + (("|" + os.environ["QUOTA_REGEX"]) if os.environ.get("QUOTA_REGEX") else ""), re.I)
TRANSIENT = re.compile(r"rate.?limit|\b429\b|too many requests|overloaded", re.I)
RETRY_AT = re.compile(r"try again at ([A-Z][a-z]{2,8} \d{1,2}(?:st|nd|rd|th)?, \d{4},? \d{1,2}:\d{2} ?[AP]M)", re.I)

# A worker that exits non-zero this fast did no research.
FAST_FAIL_SECONDS = 90
# This many consecutive fast failures in one pool = systemic failure (auth, network, wording change).
FAST_FAIL_STREAK = 12


def utc_now():
    return time.strftime("%FT%TZ", time.gmtime())


def rows(path):
    """Yield the JSON objects of a JSONL file, skipping blank or broken lines."""
    path = Path(path)
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            try:
                yield json.loads(line)
            except ValueError:
                continue


def append_history(event, **fields):
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY.open("a") as out:
        print(json.dumps({"utc": utc_now(), "event": event, **fields}), file=out)


def _tail(path, limit=65536):
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - limit))
            return handle.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _error_messages(stdout_path):
    """Messages from structured *error events* only (never from the agent's own prose)."""
    for line in _tail(stdout_path).splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = str(event.get("type", ""))
        error = event.get("error")
        item = event.get("item") if isinstance(event.get("item"), dict) else {}
        if kind == "error" or "fail" in kind or kind.endswith(".error") or item.get("type") == "error":
            parts = [event.get("message"), item.get("message")]
            parts.append(error.get("message") if isinstance(error, dict) else error)
            yield " ".join(str(p) for p in parts if p)


def parse_retry_at(message):
    """Best-effort parse of 'try again at <date>' from a quota message; None if absent."""
    match = RETRY_AT.search(message)
    if not match:
        return None
    text = re.sub(r"(\d)(st|nd|rd|th)", r"\1", match.group(1)).replace(",", "")
    for fmt in ("%b %d %Y %I:%M %p", "%B %d %Y %I:%M %p", "%b %d %Y %I:%M%p", "%B %d %Y %I:%M%p"):
        try:
            # No zone is stated by providers; treat as UTC and leave a margin at the point of use.
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def classify(stdout_path, stderr_path):
    """Return ``(kind, message)`` with kind in ``{"quota", "rate", None}``."""
    messages = list(_error_messages(stdout_path))
    for message in messages:
        if HARD_QUOTA.search(message):
            return "quota", message
    for message in messages:
        if TRANSIENT.search(message):
            return "rate", message
    error = _tail(stderr_path, 16384)
    if HARD_QUOTA.search(error):
        return "quota", error[-400:]
    if TRANSIENT.search(error):
        return "rate", error[-400:]
    return None, ""


def write_pause(reason, until=None, manual=False, detail=""):
    """Atomically write PAUSED.json and return its body."""
    PAUSE.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "utc": utc_now(),
        "reason": reason,
        "until": until.strftime("%FT%TZ") if until else None,
        "manual": bool(manual),
        "detail": detail[:500],
    }
    tmp = PAUSE.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=2) + "\n")
    tmp.replace(PAUSE)
    return body


def paused(now=None):
    """Return the pause record if work must not start, else None."""
    if not PAUSE.exists():
        return None
    try:
        body = json.loads(PAUSE.read_text())
    except ValueError:
        return {"reason": "unreadable pause file", "manual": True}
    if body.get("manual"):
        return body
    until = body.get("until")
    if until:
        now = now or datetime.now(timezone.utc)
        if now < datetime.strptime(until, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc):
            return body
        return None
    return body
