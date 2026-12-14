#!/usr/bin/env python3
"""Stdlib-only installer and migration tool for clearance agy hooks."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent

HOOK_NAMESPACE = "clearance"
LEGACY_NAMESPACE = "staged-plan-workflow"
DEFAULT_TIMEOUT = 15


def default_hooks_json_path() -> Path:
    """Return the default global agy hooks.json path."""
    return Path.home() / ".gemini" / "config" / "hooks.json"


def legacy_staged_plan_script_path() -> Path:
    """Return the legacy standalone staged-plan.py path."""
    return Path.home() / ".gemini" / "config" / "hooks" / "staged-plan.py"


def resolve_hook_scripts(repo_root: Path = _REPO_ROOT) -> tuple[Path, Path]:
    """Resolve absolute paths to staged_plan_hook.py and clearance_hook.py."""
    hook_dir = repo_root.resolve() / "hook"
    staged_plan = (hook_dir / "staged_plan_hook.py").resolve()
    grill = (hook_dir / "clearance_hook.py").resolve()
    return staged_plan, grill


def _hook_entry(script_path: Path, timeout: int = DEFAULT_TIMEOUT) -> list[dict[str, Any]]:
    return [
        {
            "type": "command",
            "command": str(script_path),
            "timeout": timeout,
        }
    ]


@dataclass(frozen=True)
class PlanResult:
    """Computed hooks.json mutation result."""

    hooks_json_path: Path
    backup_path: Path | None
    changed: bool
    removed_legacy_namespace: bool
    legacy_script_exists: bool
    legacy_script_path: Path
    updated_config: dict[str, Any]


def build_updated_config(
    existing: dict[str, Any],
    *,
    include_staged_plan: bool = True,
    include_grill: bool = True,
    uninstall: bool = False,
    repo_root: Path = _REPO_ROOT,
) -> tuple[dict[str, Any], bool]:
    """Compute the next hooks.json dict and whether legacy staged-plan-workflow was removed."""
    updated: dict[str, Any] = copy.deepcopy(existing)
    removed_legacy = False

    if uninstall:
        updated.pop(HOOK_NAMESPACE, None)
        return updated, False

    if LEGACY_NAMESPACE in updated:
        updated.pop(LEGACY_NAMESPACE, None)
        removed_legacy = True

    staged_plan_path, grill_path = resolve_hook_scripts(repo_root)
    existing_ns = updated.get(HOOK_NAMESPACE)
    clearance_entry: dict[str, Any] = (
        dict(existing_ns) if isinstance(existing_ns, dict) else {}
    )

    if include_staged_plan:
        clearance_entry["SessionStart"] = _hook_entry(staged_plan_path)
    else:
        clearance_entry.pop("SessionStart", None)

    if include_grill:
        clearance_entry["PreInvocation"] = _hook_entry(grill_path)
    else:
        clearance_entry.pop("PreInvocation", None)

    if clearance_entry:
        updated[HOOK_NAMESPACE] = clearance_entry
    else:
        updated.pop(HOOK_NAMESPACE, None)

    return updated, removed_legacy


def _load_hooks_json(path: Path) -> tuple[dict[str, Any], bool]:
    """Load hooks.json if present; return (data, existed)."""
    if not path.exists():
        return {}, False
    raw = path.read_text(encoding="utf-8")
    try:
        parsed: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object at root of {path}, got {type(parsed).__name__}")
    return parsed, True


def _write_atomic_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON atomically via a temporary file in the target directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def install_hooks(
    hooks_json_path: Path | None = None,
    *,
    include_staged_plan: bool = True,
    include_grill: bool = True,
    uninstall: bool = False,
    dry_run: bool = False,
    repo_root: Path = _REPO_ROOT,
) -> PlanResult:
    """Install, migrate, or uninstall clearance hooks in hooks.json."""
    target = (hooks_json_path or default_hooks_json_path()).expanduser()
    staged_plan_path, grill_path = resolve_hook_scripts(repo_root)

    if not uninstall:
        if include_staged_plan and not staged_plan_path.is_file():
            raise FileNotFoundError(f"Hook script not found: {staged_plan_path}")
        if include_grill and not grill_path.is_file():
            raise FileNotFoundError(f"Hook script not found: {grill_path}")

    existing, existed = _load_hooks_json(target)
    updated, removed_legacy = build_updated_config(
        existing,
        include_staged_plan=include_staged_plan,
        include_grill=include_grill,
        uninstall=uninstall,
        repo_root=repo_root,
    )

    changed = (not existed) or (updated != existing)
    backup_path: Path | None = None

    if changed and not dry_run:
        if existed:
            candidate_backup = target.with_name(f"{target.name}.bak")
            shutil.copy2(target, candidate_backup)
            backup_path = candidate_backup
        _write_atomic_json(target, updated)

    legacy_script = legacy_staged_plan_script_path()
    return PlanResult(
        hooks_json_path=target,
        backup_path=backup_path,
        changed=changed,
        removed_legacy_namespace=removed_legacy,
        legacy_script_exists=legacy_script.exists(),
        legacy_script_path=legacy_script,
        updated_config=updated,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Install or uninstall clearance SessionStart and PreInvocation hooks in agy hooks.json.",
    )
    parser.add_argument(
        "--hooks-json",
        type=Path,
        default=None,
        help="Path to hooks.json (default: ~/.gemini/config/hooks.json).",
    )
    parser.add_argument(
        "--without-staged-plan",
        action="store_true",
        help="Do not configure the SessionStart staged-plan hook.",
    )
    parser.add_argument(
        "--without-grill",
        action="store_true",
        help="Do not configure the PreInvocation /grill-me hook.",
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove the clearance entry from hooks.json while preserving other hooks.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without writing hooks.json or creating backups.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        result = install_hooks(
            hooks_json_path=args.hooks_json,
            include_staged_plan=not args.without_staged_plan,
            include_grill=not args.without_grill,
            uninstall=args.uninstall,
            dry_run=args.dry_run,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    action = "Would update" if args.dry_run else "Updated"
    if not result.changed:
        print(f"No changes needed in {result.hooks_json_path}.")
    else:
        if args.uninstall:
            print(f"{action} {result.hooks_json_path} (removed '{HOOK_NAMESPACE}').")
        else:
            print(f"{action} {result.hooks_json_path}.")
        if result.backup_path is not None:
            print(f"Backup written to {result.backup_path}.")
        if result.removed_legacy_namespace:
            verb = "Would remove" if args.dry_run else "Removed"
            print(f"{verb} legacy '{LEGACY_NAMESPACE}' entry to prevent duplicate SessionStart hooks.")

    if args.dry_run:
        print(json.dumps(result.updated_config, indent=2))

    if not args.uninstall and result.legacy_script_exists:
        print(
            f"Note: Legacy hook script still exists at {result.legacy_script_path}. "
            "It is no longer referenced by hooks.json; you may delete it manually if desired."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
