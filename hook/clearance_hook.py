#!/usr/bin/env python3
"""Zero-dependency PreInvocation hook for clearance."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

STAGE1_OPT_OUT_RE = re.compile(
    r"\b("
    r"just\s+(?:build|do|implement|ship|write|fix|run)\b|"
    r"skip\s+grill|"
    r"no\s+questions|"
    r"don'?t\s+ask|"
    r"do\s+not\s+ask|"
    r"without\s+asking|"
    r"no\s+clarification"
    r")\b",
    re.IGNORECASE,
)

STAGE1_TRACE_RE = re.compile(
    r"(Traceback \(most recent call last\):|"
    r'^\s*File ".*", line \d+|'
    r"^\s*at .*\(.*:\d+:\d+\))",
    re.MULTILINE,
)

STAGE1_PATH_RE = re.compile(
    r"""(?:^|[\s"'`(\[{,;:])(?:"""
    r"(?:~?/|(?:\.\.?/))[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*|"
    r"(?:[A-Za-z0-9_.-]+/){2,}[A-Za-z0-9_.-]+|"
    r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,10}|"
    r"[A-Za-z0-9_.-]+\.(?:py|ts|tsx|js|jsx|md|json|jsonl|ya?ml|toml|sh|bash|rs|go|java|c|cpp|h|hpp|css|scss|html|sql|env|txt|ini|cfg|conf|lock)"
    r""")(?=[\s"'`)\]},.;:]|$)"""
)

STAGE1_QUESTION_RE = re.compile(
    r"^(?:what|why|how|when|where|who|which|explain|describe|summarize|compare|"
    r"is\s+there|are\s+there|does\s+\S+|do\s+\S+|did\s+\S+)\b",
    re.IGNORECASE,
)

MAX_DECISIONS_BYTES = 5 * 1024 * 1024
SEEN_TTL_SECONDS = 30 * 24 * 3600

GRILL_SYSTEM_MESSAGE = (
    "The user's request appears underspecified. Before implementing or making changes, "
    "run a brief /grill-me style clarification interview: ask 2-4 focused, high-leverage "
    "questions to resolve key ambiguities (scope, architecture/stack, data flow, or "
    "acceptance criteria). Keep questions concise and numbered. If the user answers or "
    "tells you to proceed without questions, continue immediately."
)


def is_stage1_skip(prompt: str) -> bool:
    """Return True if the prompt should bypass Stage 2 inference."""
    stripped = prompt.strip()
    if not stripped:
        return True
    if len(stripped.split()) <= 1:
        return True
    if stripped.startswith("/"):
        return True
    if "```" in stripped:
        return True
    if STAGE1_OPT_OUT_RE.search(stripped):
        return True
    if STAGE1_TRACE_RE.search(stripped):
        return True
    if STAGE1_PATH_RE.search(stripped):
        return True
    if STAGE1_QUESTION_RE.search(stripped):
        return True
    return False


def get_seen_dir() -> Path:
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        return Path(runtime_dir) / "clearance-seen"
    return Path(tempfile.gettempdir()) / f"clearance-seen-{os.getuid()}"


def get_socket_path() -> Path:
    env_sock = os.environ.get("CLEARANCE_SOCKET_PATH")
    if env_sock:
        return Path(env_sock).expanduser()
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return Path(runtime_dir) / "clearance.sock"


def get_decisions_path() -> Path:
    state_dir = os.environ.get("CLEARANCE_STATE_DIR")
    if state_dir:
        return Path(state_dir).expanduser() / "decisions.jsonl"
    return Path.home() / ".local" / "state" / "clearance" / "decisions.jsonl"


def marker_path_for(conversation_id: str) -> Path:
    digest = hashlib.sha256(conversation_id.encode("utf-8")).hexdigest()[:32]
    return get_seen_dir() / digest


def has_seen_conversation(conversation_id: str) -> bool:
    if not conversation_id:
        return False
    try:
        return marker_path_for(conversation_id).exists()
    except OSError:
        return False


def prune_seen_markers(seen_dir: Path, max_age_s: int = SEEN_TTL_SECONDS) -> None:
    """Remove conversation marker files older than max_age_s."""
    try:
        cutoff = time.time() - max_age_s
        for entry in seen_dir.iterdir():
            if entry.is_file() and entry.stat().st_mtime < cutoff:
                entry.unlink(missing_ok=True)
    except OSError:
        pass


def mark_conversation_seen(conversation_id: str) -> None:
    if not conversation_id:
        return
    try:
        marker = marker_path_for(conversation_id)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch(exist_ok=True)
        prune_seen_markers(marker.parent)
    except OSError:
        pass


def query_daemon(
    prompt: str, timeout_s: float = 0.5
) -> tuple[float, bool, float | None] | None:
    """Query the local clearance daemon with a strict timeout; fail open on any error."""
    sock_path = get_socket_path()
    if not sock_path.exists():
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout_s)
            sock.connect(str(sock_path))
            payload = (json.dumps({"text": prompt}) + "\n").encode("utf-8")
            sock.sendall(payload)
            with sock.makefile("r", encoding="utf-8", errors="replace") as reader:
                raw_line = reader.readline()
    except OSError:
        return None

    if not raw_line:
        return None

    try:
        data: Any = json.loads(raw_line)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict) or "error" in data:
        return None

    prob = data.get("prob")
    triggered = data.get("trigger")
    threshold = data.get("threshold")
    if not isinstance(prob, (int, float)) or not isinstance(triggered, bool):
        return None

    thresh_val = float(threshold) if isinstance(threshold, (int, float)) else None
    return float(prob), triggered, thresh_val


def log_decision(
    prompt: str,
    prob: float,
    triggered: bool,
    conversation_id: str = "",
    threshold: float | None = None,
) -> None:
    """Append a scored decision record to decisions.jsonl with simple size rotation."""
    record: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "conversation_id": conversation_id,
        "prompt": prompt,
        "prob": prob,
        "threshold": threshold,
        "triggered": triggered,
    }
    try:
        path = get_decisions_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size >= MAX_DECISIONS_BYTES:
            path.replace(path.with_name(f"{path.name}.1"))
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def run_hook(raw_input: str) -> dict[str, Any]:
    if not raw_input.strip():
        return {}
    try:
        payload: Any = json.loads(raw_input)
    except json.JSONDecodeError:
        return {}

    if not isinstance(payload, dict):
        return {}
    if payload.get("invocationNum") != 0:
        return {}

    prompt = payload.get("lastUserInput")
    if not isinstance(prompt, str) or not prompt.strip():
        return {}

    conversation_id = payload.get("conversationId")
    if not isinstance(conversation_id, str):
        conversation_id = ""

    if has_seen_conversation(conversation_id):
        return {}

    if is_stage1_skip(prompt):
        return {}

    result = query_daemon(prompt, timeout_s=0.5)
    if result is None:
        return {}

    prob, triggered, threshold = result
    log_decision(prompt, prob, triggered, conversation_id=conversation_id, threshold=threshold)

    if not triggered:
        return {}

    mark_conversation_seen(conversation_id)

    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": GRILL_SYSTEM_MESSAGE,
                }
            }
        ]
    }


def main() -> None:
    try:
        raw_input = sys.stdin.read()
        output = run_hook(raw_input)
    except Exception:
        output = {}
    sys.stdout.write(json.dumps(output) + "\n")


if __name__ == "__main__":
    main()
