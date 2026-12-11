"""Unit tests for hook/clearance_hook.py."""

from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from hook import clearance_hook as ch


class TestStage1Filters(unittest.TestCase):
    def test_paths_match_stage1(self) -> None:
        path_prompts = [
            "Read plan.md first and implement Phase 2",
            "Check /home/leocura/app.py for bugs",
            'Update "src/app.py" and (daemon/server.py) or trainer/train.py.',
            "Refactor src/api/auth to use JWT",
            "Edit ~/config/settings.json",
            "Run ./scripts/retrain.sh now",
        ]
        for prompt in path_prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(ch.is_stage1_skip(prompt), f"Expected skip for: {prompt}")

    def test_non_paths_do_not_match_stage1(self) -> None:
        non_path_prompts = [
            "Build an admin panel",
            "Build a read/write cache for sessions",
            "Add dark mode to the app",
        ]
        for prompt in non_path_prompts:
            with self.subTest(prompt=prompt):
                self.assertFalse(ch.is_stage1_skip(prompt), f"Unexpected skip for: {prompt}")

    def test_questions_match_stage1(self) -> None:
        for prompt in (
            "How does auth work here?",
            "Why did this test fail?",
            "Explain the daemon architecture",
            "What does retrain.sh do?",
        ):
            with self.subTest(prompt=prompt):
                self.assertTrue(ch.is_stage1_skip(prompt))


class TestHookFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.env_patch = mock.patch.dict(
            os.environ,
            {
                "XDG_RUNTIME_DIR": str(self.tmp_path / "runtime"),
                "CLEARANCE_STATE_DIR": str(self.tmp_path / "state"),
                "CLEARANCE_SOCKET_PATH": str(self.tmp_path / "missing.sock"),
            },
        )
        self.env_patch.start()

    def tearDown(self) -> None:
        self.env_patch.stop()
        self.tmp.cleanup()

    def _payload(self, text: str, conv_id: str = "conv-1") -> str:
        return json.dumps(
            {
                "invocationNum": 0,
                "lastUserInput": text,
                "conversationId": conv_id,
            }
        )

    def test_daemon_unavailable_does_not_mark_seen(self) -> None:
        out = ch.run_hook(self._payload("build an admin panel"))
        self.assertEqual(out, {})
        self.assertFalse(ch.has_seen_conversation("conv-1"))

    def test_not_triggered_does_not_mark_seen_and_logs_utf8(self) -> None:
        with mock.patch.object(ch, "query_daemon", return_value=(0.25, False, 0.8)):
            out = ch.run_hook(self._payload("implementação clara sem ambiguidade"))
        self.assertEqual(out, {})
        self.assertFalse(ch.has_seen_conversation("conv-1"))

        decisions = (self.tmp_path / "state" / "decisions.jsonl").read_text(encoding="utf-8")
        self.assertIn("implementação clara", decisions)
        rec = json.loads(decisions.strip())
        self.assertEqual(rec["conversation_id"], "conv-1")
        self.assertEqual(rec["threshold"], 0.8)
        self.assertFalse(rec["triggered"])

    def test_triggered_marks_seen_and_blocks_next_turn(self) -> None:
        with mock.patch.object(ch, "query_daemon", return_value=(0.95, True, 0.8)):
            out1 = ch.run_hook(self._payload("build an app"))
        self.assertIn("injectSteps", out1)
        self.assertTrue(ch.has_seen_conversation("conv-1"))

        with mock.patch.object(ch, "query_daemon", side_effect=AssertionError("should not query")):
            out2 = ch.run_hook(self._payload("build another app"))
        self.assertEqual(out2, {})

    def test_decisions_log_rotation(self) -> None:
        decisions_path = ch.get_decisions_path()
        decisions_path.parent.mkdir(parents=True, exist_ok=True)
        decisions_path.write_bytes(b"x" * ch.MAX_DECISIONS_BYTES)

        ch.log_decision("hello", 0.5, False, conversation_id="c1", threshold=0.8)
        self.assertTrue(decisions_path.with_name("decisions.jsonl.1").exists())
        self.assertLess(decisions_path.stat().st_size, 1024)

    def test_stale_seen_markers_are_pruned(self) -> None:
        stale = ch.marker_path_for("old-conv")
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.touch()
        old_ts = 1_000_000_000
        os.utime(stale, (old_ts, old_ts))

        ch.mark_conversation_seen("fresh-conv")
        self.assertFalse(stale.exists())
        self.assertTrue(ch.marker_path_for("fresh-conv").exists())

    def test_query_daemon_over_unix_socket(self) -> None:
        sock_path = self.tmp_path / "test.sock"
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_path))
        srv.listen(1)

        def _serve_one() -> None:
            conn, _ = srv.accept()
            with conn:
                conn.recv(4096)
                conn.sendall(b'{"prob": 0.91, "trigger": true, "threshold": 0.8}\n')

        t = threading.Thread(target=_serve_one, daemon=True)
        t.start()
        try:
            with mock.patch.dict(os.environ, {"CLEARANCE_SOCKET_PATH": str(sock_path)}):
                res = ch.query_daemon("build an app", timeout_s=1.0)
            self.assertEqual(res, (0.91, True, 0.8))
        finally:
            t.join(timeout=1.0)
            srv.close()


if __name__ == "__main__":
    unittest.main()
