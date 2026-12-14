"""Unit tests for hook/install_hooks.py and hook/install_hooks.sh."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from hook import install_hooks as ih


class TestInstallHooks(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fake_home = self.root / "home"
        self.fake_home.mkdir()
        self.hooks_json = self.fake_home / ".gemini" / "config" / "hooks.json"
        self.staged_plan_path, self.grill_path = ih.resolve_hook_scripts()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_fresh_install_creates_hooks_json_without_backup(self) -> None:
        with mock.patch.dict(os.environ, {"HOME": str(self.fake_home)}):
            result = ih.install_hooks(hooks_json_path=self.hooks_json)

        self.assertTrue(result.changed)
        self.assertIsNone(result.backup_path)
        self.assertFalse(result.removed_legacy_namespace)
        self.assertTrue(self.hooks_json.is_file())
        self.assertFalse(self.hooks_json.with_name("hooks.json.bak").exists())

        data = json.loads(self.hooks_json.read_text(encoding="utf-8"))
        self.assertEqual(
            data,
            {
                "clearance": {
                    "SessionStart": [
                        {
                            "type": "command",
                            "command": str(self.staged_plan_path),
                            "timeout": 15,
                        }
                    ],
                    "PreInvocation": [
                        {
                            "type": "command",
                            "command": str(self.grill_path),
                            "timeout": 15,
                        }
                    ],
                }
            },
        )

    def test_idempotent_rerun_makes_no_changes_and_no_backup(self) -> None:
        with mock.patch.dict(os.environ, {"HOME": str(self.fake_home)}):
            first = ih.install_hooks(hooks_json_path=self.hooks_json)
            self.assertTrue(first.changed)

            second = ih.install_hooks(hooks_json_path=self.hooks_json)
            self.assertFalse(second.changed)
            self.assertIsNone(second.backup_path)
            self.assertFalse(self.hooks_json.with_name("hooks.json.bak").exists())

    def test_legacy_migration_removes_staged_plan_workflow_and_preserves_other_hooks(self) -> None:
        self.hooks_json.parent.mkdir(parents=True, exist_ok=True)
        initial = {
            "clearance": {
                "PreInvocation": [
                    {
                        "type": "command",
                        "command": "/old/path/clearance_hook.py",
                        "timeout": 15,
                    }
                ]
            },
            "staged-plan-workflow": {
                "SessionStart": [
                    {
                        "type": "command",
                        "command": "python3 /home/user/.gemini/config/hooks/staged-plan.py",
                        "timeout": 15,
                    }
                ]
            },
            "custom-user-hook": {
                "PostToolUse": [
                    {
                        "type": "command",
                        "command": "/usr/local/bin/notify.sh",
                        "timeout": 5,
                    }
                ]
            },
        }
        self.hooks_json.write_text(json.dumps(initial, indent=2) + "\n", encoding="utf-8")

        with mock.patch.dict(os.environ, {"HOME": str(self.fake_home)}):
            result = ih.install_hooks(hooks_json_path=self.hooks_json)

        self.assertTrue(result.changed)
        self.assertTrue(result.removed_legacy_namespace)
        backup = self.hooks_json.with_name("hooks.json.bak")
        self.assertEqual(result.backup_path, backup)
        self.assertEqual(json.loads(backup.read_text(encoding="utf-8")), initial)

        migrated = json.loads(self.hooks_json.read_text(encoding="utf-8"))
        self.assertNotIn("staged-plan-workflow", migrated)
        self.assertEqual(migrated["custom-user-hook"], initial["custom-user-hook"])
        self.assertEqual(
            migrated["clearance"]["SessionStart"][0]["command"],
            str(self.staged_plan_path),
        )
        self.assertEqual(
            migrated["clearance"]["PreInvocation"][0]["command"],
            str(self.grill_path),
        )

    def test_without_flags_configure_single_module_and_drop_disabled_event(self) -> None:
        with mock.patch.dict(os.environ, {"HOME": str(self.fake_home)}):
            ih.install_hooks(hooks_json_path=self.hooks_json)

            ih.install_hooks(hooks_json_path=self.hooks_json, include_staged_plan=False)
            data_no_sp = json.loads(self.hooks_json.read_text(encoding="utf-8"))
            self.assertNotIn("SessionStart", data_no_sp["clearance"])
            self.assertIn("PreInvocation", data_no_sp["clearance"])

            ih.install_hooks(hooks_json_path=self.hooks_json, include_grill=False)
            data_no_grill = json.loads(self.hooks_json.read_text(encoding="utf-8"))
            self.assertIn("SessionStart", data_no_grill["clearance"])
            self.assertNotIn("PreInvocation", data_no_grill["clearance"])

            ih.install_hooks(
                hooks_json_path=self.hooks_json,
                include_staged_plan=False,
                include_grill=False,
            )
            data_neither = json.loads(self.hooks_json.read_text(encoding="utf-8"))
            self.assertNotIn("clearance", data_neither)

    def test_dry_run_does_not_write_files_or_backups(self) -> None:
        with mock.patch.dict(os.environ, {"HOME": str(self.fake_home)}):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ih.main(["--hooks-json", str(self.hooks_json), "--dry-run"])

        self.assertEqual(rc, 0)
        self.assertFalse(self.hooks_json.exists())
        self.assertFalse(self.hooks_json.parent.exists())
        self.assertIn("Would update", buf.getvalue())
        self.assertIn("staged_plan_hook.py", buf.getvalue())
        self.assertIn("clearance_hook.py", buf.getvalue())

        # Also test dry-run against an existing legacy file
        self.hooks_json.parent.mkdir(parents=True, exist_ok=True)
        existing = {"staged-plan-workflow": {"SessionStart": []}}
        self.hooks_json.write_text(json.dumps(existing), encoding="utf-8")
        with mock.patch.dict(os.environ, {"HOME": str(self.fake_home)}):
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = ih.main(["--hooks-json", str(self.hooks_json), "--dry-run"])

        self.assertEqual(rc2, 0)
        self.assertEqual(json.loads(self.hooks_json.read_text(encoding="utf-8")), existing)
        self.assertFalse(self.hooks_json.with_name("hooks.json.bak").exists())
        self.assertIn("Would remove legacy 'staged-plan-workflow'", buf2.getvalue())

    def test_uninstall_removes_only_clearance_and_preserves_other_hooks(self) -> None:
        self.hooks_json.parent.mkdir(parents=True, exist_ok=True)
        other_hook = {"PreInvocation": [{"type": "command", "command": "/bin/true", "timeout": 5}]}
        with mock.patch.dict(os.environ, {"HOME": str(self.fake_home)}):
            ih.install_hooks(hooks_json_path=self.hooks_json)
            data = json.loads(self.hooks_json.read_text(encoding="utf-8"))
            data["other"] = other_hook
            self.hooks_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

            res = ih.install_hooks(hooks_json_path=self.hooks_json, uninstall=True)
            self.assertTrue(res.changed)
            self.assertIsNotNone(res.backup_path)
            after = json.loads(self.hooks_json.read_text(encoding="utf-8"))
            self.assertNotIn("clearance", after)
            self.assertEqual(after["other"], other_hook)

            # Second uninstall is a no-op
            res2 = ih.install_hooks(hooks_json_path=self.hooks_json, uninstall=True)
            self.assertFalse(res2.changed)

    def test_prints_notice_when_legacy_staged_plan_script_exists(self) -> None:
        legacy_script = self.fake_home / ".gemini" / "config" / "hooks" / "staged-plan.py"
        legacy_script.parent.mkdir(parents=True, exist_ok=True)
        legacy_script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")

        buf = io.StringIO()
        with mock.patch.dict(os.environ, {"HOME": str(self.fake_home)}):
            with redirect_stdout(buf):
                rc = ih.main(["--hooks-json", str(self.hooks_json)])

        self.assertEqual(rc, 0)
        self.assertIn("staged-plan.py", buf.getvalue())
        self.assertIn("no longer referenced by hooks.json", buf.getvalue())

    def test_invalid_json_returns_error_without_clobbering(self) -> None:
        self.hooks_json.parent.mkdir(parents=True, exist_ok=True)
        self.hooks_json.write_text("{bad json", encoding="utf-8")

        with mock.patch.dict(os.environ, {"HOME": str(self.fake_home)}):
            rc = ih.main(["--hooks-json", str(self.hooks_json)])

        self.assertEqual(rc, 1)
        self.assertEqual(self.hooks_json.read_text(encoding="utf-8"), "{bad json")

    def test_shell_wrapper_executes_installer(self) -> None:
        sh_path = Path(ih.__file__).resolve().with_name("install_hooks.sh")
        env = dict(os.environ, HOME=str(self.fake_home))
        proc = subprocess.run(
            [str(sh_path), "--hooks-json", str(self.hooks_json)],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(self.hooks_json.read_text(encoding="utf-8"))
        self.assertIn("clearance", data)
        self.assertIn("SessionStart", data["clearance"])
        self.assertIn("PreInvocation", data["clearance"])


if __name__ == "__main__":
    unittest.main()
