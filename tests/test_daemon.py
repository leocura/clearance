"""Unit and concurrency tests for daemon/server.py."""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from daemon import server


class FakeModel:
    """Minimal stand-in for ClearanceModel to test socket handling without ONNX files."""

    threshold = 0.8

    def predict(self, text: str) -> tuple[float, bool, float]:
        assert len(text) <= server.MAX_TEXT_CHARS or len(text) > 0
        bounded = text[: server.MAX_TEXT_CHARS]
        prob = 0.9 if len(bounded) < 30 else 0.1
        return prob, prob >= self.threshold, 1.25


class TestPoolingAndSigmoid(unittest.TestCase):
    def test_cls_norm_and_mean_norm(self) -> None:
        hidden = np.array([[[3.0, 4.0], [1.0, 0.0]]], dtype=np.float32)
        mask = np.array([[1, 1]], dtype=np.int64)

        cls_emb = server.apply_pooling(hidden, mask, "cls_norm")
        np.testing.assert_allclose(cls_emb, [[0.6, 0.8]], atol=1e-6)

        mean_emb = server.apply_pooling(hidden, mask, "mean")
        np.testing.assert_allclose(mean_emb, [[2.0, 2.0]], atol=1e-6)

    def test_sigmoid_stability(self) -> None:
        self.assertAlmostEqual(server.sigmoid(0.0), 0.5)
        self.assertGreater(server.sigmoid(500.0), 0.9999)
        self.assertLess(server.sigmoid(-500.0), 1e-10)


class TestDaemonConnections(unittest.TestCase):
    def test_handle_connection_valid_and_oversized(self) -> None:
        s1, s2 = socket.socketpair()
        model = FakeModel()
        t = threading.Thread(target=server.handle_connection, args=(s1, model), daemon=True)
        t.start()
        try:
            with s2, s2.makefile("r", encoding="utf-8") as reader:
                s2.sendall(b'{"text": "build an app"}\n')
                resp = json.loads(reader.readline())
                self.assertEqual(resp["prob"], 0.9)
                self.assertTrue(resp["trigger"])
                self.assertEqual(resp["threshold"], 0.8)

                huge = json.dumps({"text": "a" * (server.MAX_LINE_BYTES + 100)}) + "\n"
                s2.sendall(huge.encode("utf-8"))
                err_resp = json.loads(reader.readline())
                self.assertIn("error", err_resp)
        finally:
            t.join(timeout=2.0)

    def test_stalled_client_does_not_block_concurrent_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            sock_path = Path(tmp_dir) / "concurrent.sock"
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(8)
            model = FakeModel()

            stop_event = threading.Event()

            def _accept_loop() -> None:
                srv.settimeout(0.1)
                with ThreadPoolExecutor(max_workers=4) as pool:
                    while not stop_event.is_set():
                        try:
                            conn, _ = srv.accept()
                        except TimeoutError:
                            continue
                        pool.submit(server.handle_connection, conn, model)

            accept_thread = threading.Thread(target=_accept_loop, daemon=True)
            accept_thread.start()

            stalled = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            fast = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                stalled.connect(str(sock_path))
                stalled.sendall(b'{"text": "incomplete')  # no newline -> stalls

                t0 = time.monotonic()
                fast.settimeout(0.4)
                fast.connect(str(sock_path))
                fast.sendall(b'{"text": "build an app"}\n')
                with fast.makefile("r", encoding="utf-8") as reader:
                    resp = json.loads(reader.readline())
                elapsed = time.monotonic() - t0

                self.assertTrue(resp["trigger"])
                self.assertLess(elapsed, 0.35)
            finally:
                stalled.close()
                fast.close()
                stop_event.set()
                accept_thread.join(timeout=2.0)
                srv.close()


if __name__ == "__main__":
    unittest.main()
