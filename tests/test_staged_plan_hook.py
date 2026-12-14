"""Unit tests for hook/plan_state.py and hook/staged_plan_hook.py."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hook import plan_state as ps
from hook import staged_plan_hook as sph


class TestPlanState(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_cwd_takes_precedence_and_falls_back_to_workspace_paths(self) -> None:
        ws1 = self.root / "ws1"
        ws2 = self.root / "ws2"
        subdir = ws1 / "sub"
        ws1.mkdir()
        ws2.mkdir()
        subdir.mkdir()

        (ws1 / "plan.md").write_text("# WS1\n## Phase 1: Init\n- [ ] Task A\n", encoding="utf-8")
        (ws2 / "plan.md").write_text("# WS2\n## Phase 9: Other\n- [ ] Task B\n", encoding="utf-8")

        # cwd has no plan.md -> falls back to workspacePaths[0]
        status = ps.find_active_plan(subdir, [str(ws1), str(ws2)])
        self.assertIsNotNone(status)
        assert status is not None
        self.assertEqual(status.path, ws1 / "plan.md")
        self.assertTrue(status.is_active)
        self.assertEqual(status.next_phase, "Phase 1: Init")

        # cwd has its own plan.md -> takes precedence over workspacePaths
        (subdir / "plan.md").write_text("# Sub\n## Phase 2: Local\n- [ ] Local\n", encoding="utf-8")
        status_local = ps.find_active_plan(subdir, [str(ws1), str(ws2)])
        assert status_local is not None
        self.assertEqual(status_local.path, subdir / "plan.md")
        self.assertEqual(status_local.next_phase, "Phase 2: Local")

    def test_deduplicates_cwd_and_workspace_paths(self) -> None:
        ws = self.root / "ws"
        ws.mkdir()
        seen_dirs = ps._iter_search_dirs(str(ws), [str(ws), str(ws / "."), str(self.root / "missing")])
        self.assertEqual(len(seen_dirs), 1)
        self.assertEqual(seen_dirs[0].resolve(), ws.resolve())

    def test_uppercase_plan_md_fallback_and_lowercase_priority(self) -> None:
        ws = self.root / "ws"
        ws.mkdir()
        upper = ws / "PLAN.md"
        upper.write_text("# Upper\n- [ ] Phase 1: Upper\n", encoding="utf-8")

        status = ps.find_active_plan(ws)
        assert status is not None
        self.assertEqual(status.path, upper)
        self.assertTrue(status.is_active)
        self.assertEqual(status.next_phase, "Phase 1: Upper")

        lower = ws / "plan.md"
        lower.write_text("# Lower\n- [ ] Phase 1: Lower\n", encoding="utf-8")
        status2 = ps.find_active_plan(ws)
        assert status2 is not None
        self.assertEqual(status2.path, lower)
        self.assertEqual(status2.next_phase, "Phase 1: Lower")

    def test_ignores_fenced_code_blocks_for_checkboxes_and_headings(self) -> None:
        ws = self.root / "ws"
        ws.mkdir()
        content = (
            "# Completed Feature\n"
            "## Phase 1: Done\n"
            "- [x] Real task done\n"
            "\n"
            "```markdown\n"
            "## Phase 99: Example Only\n"
            "- [ ] Example unchecked task inside backtick fence\n"
            "```\n"
            "\n"
            "~~~\n"
            "- [ ] Example unchecked task inside tilde fence\n"
            "~~~\n"
            "\n"
            "````markdown\n"
            "```\n"
            "- [ ] Nested backticks inside 4-backtick fence\n"
            "```\n"
            "````\n"
        )
        (ws / "plan.md").write_text(content, encoding="utf-8")

        status = ps.find_active_plan(ws)
        assert status is not None
        self.assertFalse(status.is_active)
        self.assertEqual(status.pending_count, 0)
        self.assertEqual(status.completed_count, 1)
        self.assertIsNone(status.next_phase)

    def test_inline_backticks_do_not_start_fence_and_next_phase_skips_completed(self) -> None:
        ws = self.root / "ws"
        ws.mkdir()
        content = (
            "# Project Plan\n"
            "Use ```inline``` syntax in notes.\n"
            "\n"
            "### Phase 1: Setup\n"
            "- [x] Create skeleton\n"
            "- [X] Add config\n"
            "\n"
            "### Phase 2: Core Logic\n"
            "- [ ] Implement parser\n"
            "- [ ] Add validation\n"
        )
        (ws / "plan.md").write_text(content, encoding="utf-8")

        status = ps.find_active_plan(ws)
        assert status is not None
        self.assertTrue(status.is_active)
        self.assertEqual(status.completed_count, 2)
        self.assertEqual(status.pending_count, 2)
        self.assertEqual(status.next_phase, "Phase 2: Core Logic")

    def test_plan_without_checkboxes_is_active_with_phase_header(self) -> None:
        ws = self.root / "ws"
        ws.mkdir()
        (ws / "plan.md").write_text(
            "# Plan\n## Phase 1: Architecture\nDetails to be filled.\n",
            encoding="utf-8",
        )
        status = ps.find_active_plan(ws)
        assert status is not None
        self.assertTrue(status.is_active)
        self.assertEqual(status.pending_count, 0)
        self.assertEqual(status.completed_count, 0)
        self.assertEqual(status.next_phase, "Phase 1: Architecture")


class TestStagedPlanHook(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _extract_message(self, output: dict[str, object]) -> str:
        steps = output["injectSteps"]
        assert isinstance(steps, list)
        return str(steps[0]["systemMessage"]["systemMessage"])

    def test_new_plan_prompt_when_missing_plan(self) -> None:
        payload = json.dumps({"cwd": str(self.root), "hookEventName": "SessionStart"})
        out = sph.run_hook(payload)
        msg = self._extract_message(out)
        self.assertIn("STAGED IMPLEMENTATION WORKFLOW", msg)
        self.assertIn("/grill-me", msg)
        self.assertIn("plan.md", msg)

    def test_completed_plan_switches_to_new_plan_prompt_with_note(self) -> None:
        (self.root / "PLAN.md").write_text("# Old\n- [x] Done\n", encoding="utf-8")
        payload = json.dumps({"cwd": str(self.root), "hookEventName": "SessionStart"})
        out = sph.run_hook(payload)
        msg = self._extract_message(out)
        self.assertIn("STAGED IMPLEMENTATION WORKFLOW", msg)
        self.assertIn("`PLAN.md` exists in this workspace and appears fully completed", msg)

    def test_active_plan_resume_prompt_includes_next_phase_and_counts(self) -> None:
        plan = self.root / "plan.md"
        plan.write_text(
            "# Feature\n"
            "### Phase 1: Foundation\n"
            "- [x] Done step\n"
            "### Phase 2: Integration\n"
            "- [ ] Wire hook\n"
            "- [ ] Write tests\n",
            encoding="utf-8",
        )
        payload = json.dumps(
            {
                "cwd": "",
                "workspacePaths": [str(self.root)],
                "hookEventName": "SessionStart",
            }
        )
        out = sph.run_hook(payload)
        msg = self._extract_message(out)
        self.assertIn(f"ACTIVE STAGED PLAN DETECTED: `{plan}`", msg)
        self.assertIn("Next incomplete phase: Phase 2: Integration", msg)
        self.assertIn("Progress: 1 completed, 2 remaining.", msg)
        self.assertIn("Read plan.md first and implement Phase N", msg)

    def test_module_disable_toggles_return_empty_dict(self) -> None:
        payload = json.dumps({"cwd": str(self.root), "hookEventName": "SessionStart"})
        for env_patch in (
            {"CLEARANCE_STAGED_PLAN": "0"},
            {"CLEARANCE_STAGED_PLAN": "false"},
            {"CLEARANCE_STAGED_PLAN": "off"},
            {"CLEARANCE_DISABLE_MODULES": "staged_plan"},
            {"CLEARANCE_DISABLE_MODULES": "grill, staged_plan"},
            {"CLEARANCE_DISABLE_MODULES": "staged-plan"},
        ):
            with self.subTest(env=env_patch):
                with mock.patch.dict(os.environ, env_patch, clear=False):
                    self.assertEqual(sph.run_hook(payload), {})

        with mock.patch.dict(os.environ, {"CLEARANCE_STAGED_PLAN": "1"}, clear=False):
            out = sph.run_hook(payload)
            self.assertIn("injectSteps", out)

    def test_malformed_or_empty_stdin_fails_open(self) -> None:
        for raw in ("", "   ", "{not json", "[]", '"hello"', "null"):
            with self.subTest(raw=raw):
                self.assertEqual(sph.run_hook(raw), {})

    def test_direct_executable_invocation_from_unrelated_cwd(self) -> None:
        script = Path(sph.__file__).resolve()
        self.assertTrue(os.access(script, os.X_OK), f"{script} must be executable")
        (self.root / "plan.md").write_text(
            "# Direct Exec\n## Phase 1: Smoke\n- [ ] Verify\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [str(script)],
            input=json.dumps({"cwd": str(self.root), "hookEventName": "SessionStart"}),
            text=True,
            capture_output=True,
            cwd=tempfile.gettempdir(),
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        msg = self._extract_message(data)
        self.assertIn("Next incomplete phase: Phase 1: Smoke", msg)


if __name__ == "__main__":
    unittest.main()
