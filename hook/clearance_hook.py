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

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from hook.plan_state import find_active_plan
except ImportError:
    try:
        from plan_state import find_active_plan  # type: ignore[import-not-found,no-redef]
    except ImportError:
        find_active_plan = None  # type: ignore[assignment]

_FALSY_ENV = frozenset({"0", "false", "no", "off"})

STAGE1_OPT_OUT_RE = re.compile(
    r"\b("
    r"just\s+(?:build|do|implement|ship|write|fix|run)\b|"
    r"skip\s+grill|"
    r"no\s+questions|"
    r"don'?t\s+ask|"
    r"do\s+not\s+ask|"
    r"without\s+asking|"
    r"no\s+clarification|"
    r"s[oó]\s+faz|"
    r"sem\s+perguntas?|"
    r"vai\s+direto|"
    r"pula\s+(?:o\s+)?grill|"
    r"pode\s+fazer\s+direto|"
    r"n[aã]o\s+pergunt[ae]"
    r")\b",
    re.IGNORECASE,
)

STAGE1_TRACE_RE = re.compile(
    r"(Traceback \(most recent call last\):|"
    r'^\s*File ".*", line \d+|'
    r"^\s*at .*\(.*:\d+:\d+\))",
    re.MULTILINE,
)

_CODE_PATH_EXTS = (
    r"py|ts|tsx|js|jsx|md|json|jsonl|ya?ml|toml|sh|bash|rs|go|java|c|cpp|h|hpp|"
    r"css|scss|html|sql|env|txt|ini|cfg|conf|lock"
)
_DOC_PATH_EXTS = r"pdf|docx?|xlsx?|csv"
_PATH_END = r"""(?=\.(?:[\s"'`)\]},;:]|$)|[\s"'`)\]},;:]|$)"""

STAGE1_PATH_RE = re.compile(
    rf"""(?:^|[\s"'`(\[{{,;:])(?!"""
    rf"""[A-Za-z0-9_./~-]*\.(?:{_DOC_PATH_EXTS}){_PATH_END}"""
    rf""")(?:"""
    r"(?:~?/|(?:\.\.?/))[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*|"
    r"(?:[A-Za-z0-9_.-]+/){2,}[A-Za-z0-9_.-]+|"
    r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,10}|"
    rf"[A-Za-z0-9_.-]+\.(?:{_CODE_PATH_EXTS})"
    rf"""){_PATH_END}""",
    re.IGNORECASE,
)

STAGE1_QUESTION_RE = re.compile(
    r"^(?:what|why|how|when|where|who|which|explain|describe|summarize|compare|"
    r"is\s+there|are\s+there|does\s+\S+|do\s+\S+|did\s+\S+)\b",
    re.IGNORECASE,
)

_PLAN_CONTINUATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:ok(?:ay)?|sure|yes|sim|beleza|certo|perfeito|agora|please|por\s+favor|"
        r"let'?s|vamos|bora)?[\s,!.:-]*"
        r"(?:continue|proceed|resume|keep\s+going|carry\s+on|go\s+ahead|"
        r"continua(?:r)?|prossegu(?:ir|e)|prossiga|retoma(?:r|e)|segu(?:ir|e)|"
        r"pode\s+(?:continuar|prosseguir|seguir))[\s!?.]*$",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:phase|fase|etapa)\s+\d+\b", re.IGNORECASE),
    re.compile(
        r"\b(?:next|current|upcoming|following)\s+(?:phase|stage|step|task)\b|"
        r"\b(?:pr[oó]xim[ao]\s+(?:fase|etapa|passo|tarefa)|(?:fase|etapa)\s+atual)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:continue|proceed(?:\s+with)?|resume|follow|execute|run|implement|"
        r"start|begin|finish|complete|do|work\s+on|read|check)\s+"
        r"(?:with\s+)?(?:the\s+|this\s+|our\s+)?"
        r"(?:(?:staged\s+)?plan\b|step\s+\d+\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:continua(?:r)?|continue|prossegu(?:ir|e)|prossiga|retoma(?:r|e)|"
        r"segu(?:ir|e)|executa(?:r|e)|implementa(?:r|e)|inicia(?:r|e)|"
        r"come[çc]a(?:r|e)|termina(?:r|e)|finaliza(?:r|e)|l[eê]|leia|ler)\s+"
        r"(?:com\s+)?(?:[ao]\s+|ess[ea]\s+|est[ea]\s+|noss[ao]\s+)?"
        r"(?:plano\b|passo\s+\d+\b)|"
        r"\bfaz(?:er)?\s+(?:o\s+)?passo\s+\d+\b",
        re.IGNORECASE,
    ),
)

MAX_DECISIONS_BYTES = 5 * 1024 * 1024
SEEN_TTL_SECONDS = 30 * 24 * 3600

DEFAULT_PROMPT_TYPE = "code"

GRILL_TEMPLATES: dict[str, dict[str, str]] = {
    "code": {
        "eng": (
            "scope, architecture/stack, technical constraints, edge cases, "
            "and acceptance criteria"
        ),
        "por": (
            "escopo, arquitetura/stack, restrições técnicas, casos de borda "
            "e critérios de aceite"
        ),
    },
    "doc": {
        "eng": (
            "analysis/extraction goal, target fields or discrepancies, output format "
            "(JSON, CSV, Markdown table), and rule for missing fields or OCR failures"
        ),
        "por": (
            "objetivo da análise/extração, campos ou divergências-alvo, formato de saída "
            "(JSON, CSV, tabela Markdown) e regra para campos ausentes ou falha de OCR"
        ),
    },
    "legal": {
        "eng": (
            "represented party / procedural posture, priority thesis or risk, deliverable format "
            "(legal filing, memo, comparison matrix), and deadlines/jurisdiction"
        ),
        "por": (
            "parte representada / polo processual, tese ou risco prioritário, formato da entrega "
            "(peça, parecer, matriz comparativa) e prazos/jurisdição"
        ),
    },
}

LANG_INSTRUCTIONS: dict[str, str] = {
    "por": "Conduza toda a entrevista em português brasileiro (pt-BR).",
    "eng": "Conduct the entire interview in English.",
}


def build_grill_message(prompt_type: str | None, lang: str | None) -> str:
    """Select the /grill-me template for (type, lang) with explicit language guidance."""
    resolved_type = prompt_type if prompt_type in GRILL_TEMPLATES else DEFAULT_PROMPT_TYPE
    lang_key = lang if lang in ("eng", "por") else "eng"
    focus = GRILL_TEMPLATES[resolved_type][lang_key]
    lang_instruction = LANG_INSTRUCTIONS.get(
        lang or "",
        "Conduct the interview in the same language as the user's request.",
    )
    if lang == "por":
        return (
            f"O pedido do usuário parece subespecificado (domínio: {resolved_type}). "
            "Antes de prosseguir ou fazer alterações, conduza uma breve entrevista de "
            "esclarecimento no estilo /grill-me: faça de 2 a 4 perguntas objetivas e de alto "
            f"impacto para resolver ambiguidades sobre {focus}. "
            "Mantenha as perguntas concisas e numeradas. "
            f"{lang_instruction} "
            "Se o usuário responder ou pedir para prosseguir sem perguntas, continue imediatamente."
        )
    return (
        f"The user's request appears underspecified (domain: {resolved_type}). "
        "Before implementing or making changes, run a brief /grill-me style clarification "
        "interview: ask 2-4 focused, high-leverage questions to resolve key ambiguities "
        f"around {focus}. Keep questions concise and numbered. "
        f"{lang_instruction} "
        "If the user answers or tells you to proceed without questions, continue immediately."
    )


def is_module_enabled() -> bool:
    """Return False when the grill module is disabled via environment toggles."""
    toggle = os.environ.get("CLEARANCE_GRILL", "").strip().lower()
    if toggle in _FALSY_ENV:
        return False

    disabled_raw = os.environ.get("CLEARANCE_DISABLE_MODULES", "")
    if disabled_raw:
        disabled = {
            part.strip().lower().replace("-", "_")
            for part in disabled_raw.split(",")
            if part.strip()
        }
        if "grill" in disabled:
            return False

    return True


def is_plan_continuation(prompt: str) -> bool:
    """Return True if the prompt looks like a plan or phase continuation request."""
    stripped = prompt.strip()
    if not stripped:
        return False
    return any(pattern.search(stripped) for pattern in _PLAN_CONTINUATION_PATTERNS)


def _extract_workspace_context(payload: dict[str, Any]) -> tuple[str, list[str] | None]:
    raw_cwd = payload.get("cwd")
    cwd = raw_cwd if isinstance(raw_cwd, str) else ""

    raw_workspaces = payload.get("workspacePaths")
    workspace_paths: list[str] | None = None
    if isinstance(raw_workspaces, list):
        workspace_paths = [p for p in raw_workspaces if isinstance(p, str) and p]

    return cwd, workspace_paths


def is_active_plan_continuation(prompt: str, payload: dict[str, Any]) -> bool:
    """Return True when an active plan.md exists and the prompt continues the plan."""
    if find_active_plan is None:
        return False
    if not is_plan_continuation(prompt):
        return False
    cwd, workspace_paths = _extract_workspace_context(payload)
    status = find_active_plan(cwd, workspace_paths)
    return status is not None and status.is_active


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


def query_daemon(prompt: str, timeout_s: float = 0.5) -> dict[str, Any] | None:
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
    if (
        isinstance(prob, bool)
        or not isinstance(prob, (int, float))
        or not isinstance(triggered, bool)
    ):
        return None

    threshold = data.get("threshold")
    thresh_val = (
        float(threshold)
        if isinstance(threshold, (int, float)) and not isinstance(threshold, bool)
        else None
    )
    lang = data.get("lang")
    lang_prob = data.get("lang_prob")
    prompt_type = data.get("type")
    type_prob = data.get("type_prob")

    return {
        "prob": float(prob),
        "trigger": triggered,
        "threshold": thresh_val,
        "lang": lang if isinstance(lang, str) else None,
        "lang_prob": (
            float(lang_prob)
            if isinstance(lang_prob, (int, float)) and not isinstance(lang_prob, bool)
            else None
        ),
        "type": prompt_type if isinstance(prompt_type, str) else None,
        "type_prob": (
            float(type_prob)
            if isinstance(type_prob, (int, float)) and not isinstance(type_prob, bool)
            else None
        ),
    }


def log_decision(
    prompt: str,
    prob: float,
    triggered: bool,
    conversation_id: str = "",
    threshold: float | None = None,
    lang: str | None = None,
    lang_prob: float | None = None,
    prompt_type: str | None = None,
    type_prob: float | None = None,
) -> None:
    """Append a scored multi-axis decision record to decisions.jsonl with size rotation."""
    record: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "conversation_id": conversation_id,
        "prompt": prompt,
        "prob": prob,
        "threshold": threshold,
        "triggered": triggered,
        "lang": lang,
        "lang_prob": lang_prob,
        "type": prompt_type,
        "type_prob": type_prob,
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
    if not is_module_enabled():
        return {}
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

    if is_active_plan_continuation(prompt, payload):
        return {}

    result = query_daemon(prompt, timeout_s=0.5)
    if result is None:
        return {}

    prob = float(result["prob"])
    triggered = bool(result["trigger"])
    threshold = result.get("threshold")
    lang = result.get("lang")
    lang_prob = result.get("lang_prob")
    prompt_type = result.get("type")
    type_prob = result.get("type_prob")

    log_decision(
        prompt,
        prob,
        triggered,
        conversation_id=conversation_id,
        threshold=threshold,
        lang=lang,
        lang_prob=lang_prob,
        prompt_type=prompt_type,
        type_prob=type_prob,
    )

    if not triggered:
        return {}

    mark_conversation_seen(conversation_id)

    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": build_grill_message(prompt_type, lang),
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
