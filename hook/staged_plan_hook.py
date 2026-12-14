#!/usr/bin/env python3
"""Zero-dependency SessionStart hook for staged plan.md workflow."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hook.plan_state import PlanStatus, find_active_plan

_FALSY_ENV = frozenset({"0", "false", "no", "off"})


def is_module_enabled() -> bool:
    """Return False when staged_plan is disabled via clearance environment toggles."""
    toggle = os.environ.get("CLEARANCE_STAGED_PLAN", "").strip().lower()
    if toggle in _FALSY_ENV:
        return False

    disabled_raw = os.environ.get("CLEARANCE_DISABLE_MODULES", "")
    if disabled_raw:
        disabled = {
            part.strip().lower().replace("-", "_")
            for part in disabled_raw.split(",")
            if part.strip()
        }
        if "staged_plan" in disabled:
            return False

    return True


def build_new_plan_prompt(completed_plan: Path | None = None) -> str:
    """Build SessionStart instructions when no active plan.md exists."""
    extra = ""
    if completed_plan is not None:
        extra = (
            f"\nNote: `{completed_plan.name}` exists in this workspace and appears fully completed. "
            "Archive or overwrite it only when starting a new staged implementation."
        )
    return (
        "STAGED IMPLEMENTATION WORKFLOW (DEFAULT POLICY):\n"
        "Whenever the user asks to implement, build, refactor, or migrate something non-trivial "
        "(anything spanning multiple files, components, or steps that benefits from a staged plan):\n"
        "1. Do NOT jump straight into editing code. If requirements are ambiguous or a `/grill-me` "
        "clarification pass is triggered, resolve those ambiguities with the user first. Then run a "
        "structured planning pass (like `/plan`) and save the plan inside the project root as `plan.md`.\n"
        "2. Split `plan.md` into discrete, self-contained Implementation Phases (`Phase 1`, `Phase 2`, ...) "
        "sized so each phase fits cleanly in a single fresh chat context. Include `- [ ]` task checkboxes "
        "per phase, plus `## Current State` and `## Important File Paths` sections.\n"
        "3. After saving `plan.md`, STOP before writing implementation code (unless the user explicitly "
        "instructs you to start Phase 1 in this same chat). Ask the user to review `plan.md` and start "
        "Phase 1 in a new chat for fresh context.\n"
        "4. Whenever you finish an implementation phase, update `plan.md` with checked-off items (`- [x]`), "
        "the current state (decisions, verification run, remaining gotchas), and important file paths, "
        "then STOP and instruct the user to open a new chat for the next phase.\n"
        "5. Skip `plan.md` for trivial one-step edits, quick fixes, or pure Q&A."
        f"{extra}"
    )


def build_resume_plan_prompt(status: PlanStatus) -> str:
    """Build SessionStart instructions when an active plan.md is detected."""
    details: list[str] = []
    if status.next_phase:
        details.append(f"Next incomplete phase: {status.next_phase}")
    total_tasks = status.pending_count + status.completed_count
    if total_tasks > 0:
        details.append(
            f"Progress: {status.completed_count} completed, {status.pending_count} remaining."
        )
    summary = ("\n" + "\n".join(details)) if details else ""

    return (
        f"ACTIVE STAGED PLAN DETECTED: `{status.path}`\n"
        f"This workspace has an in-progress staged implementation plan.{summary}\n"
        "1. If the user is asking to continue, implement, or work on the planned feature, "
        f"READ `{status.path}` FIRST before exploring the codebase or editing any files.\n"
        "2. Execute ONLY the next single incomplete phase in `plan.md` — do not continue into "
        "subsequent phases in this same chat.\n"
        "3. When that phase is complete, UPDATE `plan.md` before finishing:\n"
        "   - Mark completed items `- [x]`.\n"
        "   - Update `## Current State` with what was implemented, key decisions, and test/build status.\n"
        "   - Update `## Important File Paths` with every key file created or modified.\n"
        "4. After updating `plan.md`, STOP and prompt the user to start a fresh chat for the next phase "
        "(give them a short prompt such as: \"Read plan.md first and implement Phase N\").\n"
        "5. If the user's request is completely unrelated to the plan (quick question or minor one-off fix), "
        "handle it normally without modifying `plan.md`."
    )


def run_hook(raw_input: str) -> dict[str, Any]:
    """Handle a SessionStart JSON payload and return the hook response dict."""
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

    raw_cwd = payload.get("cwd")
    cwd = raw_cwd if isinstance(raw_cwd, str) else ""

    raw_workspaces = payload.get("workspacePaths")
    workspace_paths: list[str] | None = None
    if isinstance(raw_workspaces, list):
        workspace_paths = [p for p in raw_workspaces if isinstance(p, str) and p]

    status = find_active_plan(cwd, workspace_paths)
    if status is not None and status.is_active:
        message = build_resume_plan_prompt(status)
    else:
        completed_plan = status.path if status is not None else None
        message = build_new_plan_prompt(completed_plan)

    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": message,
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
