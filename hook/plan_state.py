"""Shared plan.md discovery and state parsing for clearance hooks (stdlib-only)."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

PLAN_CANDIDATES: tuple[str, ...] = ("plan.md", "PLAN.md")

_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*$")
_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*#*\s*$")
_CHECKBOX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s*\[(\s|[xX])\](?:\s+(.*)|\s*)$")
_PHASE_LABEL_RE = re.compile(r"\b(?:phase|fase|step|etapa)\s+\d+\b", re.IGNORECASE)


@dataclass(frozen=True)
class PlanStatus:
    """Parsed status of a staged implementation plan file."""

    path: Path
    is_active: bool
    pending_count: int
    completed_count: int
    next_phase: str | None


def parse_plan_status(path: Path, content: str) -> PlanStatus:
    """Parse markdown checkboxes and headings outside fenced code blocks."""
    pending_count = 0
    completed_count = 0
    current_heading: tuple[int, str] | None = None
    first_phase_heading: str | None = None
    first_section_heading: str | None = None
    next_phase: str | None = None

    fence_char: str | None = None
    fence_len = 0

    for line in content.splitlines():
        if fence_char is not None:
            close_match = _FENCE_CLOSE_RE.match(line)
            if close_match:
                marker = close_match.group(1)
                if marker[0] == fence_char and len(marker) >= fence_len:
                    fence_char = None
                    fence_len = 0
            continue

        open_match = _FENCE_OPEN_RE.match(line)
        if open_match:
            marker, info = open_match.group(1), open_match.group(2)
            # CommonMark: backtick fence info strings cannot contain backticks.
            if marker[0] == "~" or "`" not in info:
                fence_char = marker[0]
                fence_len = len(marker)
                continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            text = heading_match.group(2).strip()
            if text:
                current_heading = (level, text)
                if first_section_heading is None and level >= 2:
                    first_section_heading = text
                if first_phase_heading is None and _PHASE_LABEL_RE.search(text):
                    first_phase_heading = text
            continue

        checkbox_match = _CHECKBOX_RE.match(line)
        if checkbox_match:
            mark = checkbox_match.group(1)
            item_text = (checkbox_match.group(2) or "").strip()
            if mark.lower() == "x":
                completed_count += 1
            else:
                pending_count += 1
                if next_phase is None:
                    if current_heading is not None and (
                        current_heading[0] >= 2 or _PHASE_LABEL_RE.search(current_heading[1])
                    ):
                        next_phase = current_heading[1]
                    elif item_text and _PHASE_LABEL_RE.search(item_text):
                        next_phase = item_text
                    elif current_heading is not None:
                        next_phase = current_heading[1]
                    elif item_text:
                        next_phase = item_text

    is_active = pending_count > 0 or completed_count == 0
    if not is_active:
        next_phase = None
    elif next_phase is None:
        next_phase = first_phase_heading or first_section_heading or (
            current_heading[1] if current_heading is not None else None
        )

    return PlanStatus(
        path=path,
        is_active=is_active,
        pending_count=pending_count,
        completed_count=completed_count,
        next_phase=next_phase,
    )


def _iter_search_dirs(
    cwd: str | Path | None,
    workspace_paths: Sequence[str | Path] | None = None,
) -> list[Path]:
    """Return deduplicated existing search directories in priority order."""
    raw_candidates: list[str | Path] = []
    if cwd:
        raw_candidates.append(cwd)
    if workspace_paths:
        raw_candidates.extend(p for p in workspace_paths if p)

    dirs: list[Path] = []
    seen: set[str] = set()
    for raw in raw_candidates:
        try:
            candidate = Path(raw).expanduser()
            resolved_key = os.path.normcase(str(candidate.resolve()))
        except OSError:
            continue
        if resolved_key in seen:
            continue
        seen.add(resolved_key)
        if candidate.is_dir():
            dirs.append(candidate)
    return dirs


def find_active_plan(
    cwd: str | Path | None,
    workspace_paths: Sequence[str | Path] | None = None,
) -> PlanStatus | None:
    """Locate plan.md/PLAN.md in cwd or workspace_paths and return its PlanStatus."""
    for directory in _iter_search_dirs(cwd, workspace_paths):
        for name in PLAN_CANDIDATES:
            candidate = directory / name
            if candidate.is_file():
                try:
                    content = candidate.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    return PlanStatus(
                        path=candidate,
                        is_active=True,
                        pending_count=0,
                        completed_count=0,
                        next_phase=None,
                    )
                return parse_plan_status(candidate, content)
    return None
