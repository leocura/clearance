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
from unittest import mock

import numpy as np

from daemon import server


class FakeModel:
    """Minimal stand-in for ClearanceModel to test socket handling without ONNX files."""

    threshold = 0.8

    def predict(self, text: str) -> dict[str, object]:
        assert len(text) <= server.MAX_TEXT_CHARS or len(text) > 0
        bounded = text[: server.MAX_TEXT_CHARS]
        prob = 0.9 if len(bounded) < 30 else 0.1
        return {
            "prob": prob,
            "trigger": prob >= self.threshold,
            "threshold": self.threshold,
            "lang": "eng",
            "lang_prob": 0.99,
            "type": "code",
            "type_prob": 0.95,
            "latency_ms": 1.25,
        }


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
                self.assertEqual(resp["lang"], "eng")
                self.assertEqual(resp["lang_prob"], 0.99)
                self.assertEqual(resp["type"], "code")
                self.assertEqual(resp["type_prob"], 0.95)
                self.assertEqual(resp["latency_ms"], 1.25)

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


class _FakeEncoded:
    def __init__(self) -> None:
        self.ids = [1, 2]
        self.attention_mask = [1, 1]


class _FakeTokenizer:
    def __init__(self) -> None:
        self.inputs: list[str] = []

    def enable_truncation(self, max_length: int) -> None:
        self.max_length = max_length

    def encode(self, text: str) -> _FakeEncoded:
        self.inputs.append(text)
        return _FakeEncoded()


class _FakeSession:
    def run(self, _outputs: list[str], _feed: dict[str, np.ndarray]) -> tuple[np.ndarray]:
        # Mean-normalized embedding for [[1.0, 0.0], [1.0, 0.0]] -> [1.0, 0.0]
        return (np.array([[[1.0, 0.0], [1.0, 0.0]]], dtype=np.float32),)


def _write_dummy_bundle(
    model_dir: Path,
    *,
    include_lexical: bool = True,
    intercept: float = 0.9444616,  # sigmoid(0.9444616) ~= 0.72
) -> None:
    (model_dir / "model_quantized.onnx").write_bytes(b"fake-onnx")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "head.json").write_text(
        json.dumps(
            {
                "coef": [0.0, 0.0],
                "intercept": intercept,
                "threshold": 0.80,
                "thresholds_by_type": {"code": 0.80, "doc": 0.75, "legal": 0.70},
                "prefix": "query: ",
                "pooling": "mean_norm",
                "max_length": 128,
            }
        ),
        encoding="utf-8",
    )
    if include_lexical:
        (model_dir / "lang_head.json").write_text(
            json.dumps(
                {
                    "classes": ["eng", "por"],
                    "coef": [[-3.0, 3.0]],
                    "intercept": [0.0],
                    "vectorizers": [
                        {
                            "analyzer": "char_wb",
                            "ngram_range": [2, 3],
                            "lowercase": True,
                            "sublinear_tf": True,
                            "vocab": {"co": 0, "pr": 1},
                            "idf": [1.0, 1.0],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (model_dir / "type_head.json").write_text(
            json.dumps(
                {
                    "classes": ["code", "doc", "legal"],
                    "coef": [
                        [3.0, -1.0, -1.0, 2.0, -1.0],
                        [-1.0, 3.0, -1.0, -1.0, 2.0],
                        [-1.0, -1.0, 3.0, -1.0, -1.0],
                    ],
                    "intercept": [0.0, 0.0, 0.0],
                    "vectorizers": [
                        {
                            "analyzer": "word",
                            "ngram_range": [1, 1],
                            "lowercase": True,
                            "sublinear_tf": True,
                            "vocab": {"code": 0, "pdf": 1, "legal": 2},
                            "idf": [1.0, 1.0, 1.0],
                        },
                        {
                            "analyzer": "char_wb",
                            "ngram_range": [3, 3],
                            "lowercase": True,
                            "sublinear_tf": True,
                            "vocab": {"cod": 0, "pdf": 1},
                            "idf": [1.0, 1.0],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )


class TestMultiAxisClearanceModel(unittest.TestCase):
    def test_tfidf_linear_head_binary_and_multiclass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            _write_dummy_bundle(tmp_path, include_lexical=True)
            lang_head = server.TfidfLinearHead.from_file(tmp_path / "lang_head.json")
            type_head = server.TfidfLinearHead.from_file(tmp_path / "type_head.json")

            lang, lang_prob = lang_head.predict("processo")
            self.assertEqual(lang, "por")
            self.assertGreater(lang_prob, 0.9)

            ptype, type_prob = type_head.predict("legal")
            self.assertEqual(ptype, "legal")
            self.assertGreater(type_prob, 0.8)

            ptype_code, _ = type_head.predict("code")
            self.assertEqual(ptype_code, "code")

            # Empty / out-of-vocabulary inputs should still produce valid probabilities
            oov_probs = type_head.predict_proba("zzzz qqqq")
            self.assertEqual(oov_probs.shape, (3,))
            self.assertAlmostEqual(float(np.sum(oov_probs)), 1.0, places=6)

    def test_five_artifact_bundle_applies_thresholds_by_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            _write_dummy_bundle(tmp_path, include_lexical=True)
            fake_tok = _FakeTokenizer()
            with (
                mock.patch.object(server.Tokenizer, "from_file", return_value=fake_tok),
                mock.patch.object(server.ort, "InferenceSession", return_value=_FakeSession()),
            ):
                model = server.ClearanceModel(tmp_path)

            # prob ~= 0.72: triggers for legal (0.70), does not trigger for code (0.80)
            legal_res = model.predict("processo legal")
            self.assertEqual(legal_res["lang"], "por")
            self.assertEqual(legal_res["type"], "legal")
            self.assertEqual(legal_res["threshold"], 0.70)
            self.assertTrue(legal_res["trigger"])
            self.assertGreater(legal_res["prob"], 0.71)

            code_res = model.predict("code")
            self.assertEqual(code_res["lang"], "eng")
            self.assertEqual(code_res["type"], "code")
            self.assertEqual(code_res["threshold"], 0.80)
            self.assertFalse(code_res["trigger"])

            # Verify prefix applied to ONNX tokenizer input
            self.assertEqual(fake_tok.inputs[-1], "query: code")

    def test_three_artifact_fallback_and_socket_serialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            _write_dummy_bundle(tmp_path, include_lexical=False)
            fake_tok = _FakeTokenizer()
            with (
                mock.patch.object(server.Tokenizer, "from_file", return_value=fake_tok),
                mock.patch.object(server.ort, "InferenceSession", return_value=_FakeSession()),
            ):
                model = server.ClearanceModel(tmp_path)

            s1, s2 = socket.socketpair()
            t = threading.Thread(target=server.handle_connection, args=(s1, model), daemon=True)
            t.start()
            try:
                with s2, s2.makefile("r", encoding="utf-8") as reader:
                    s2.sendall(b'{"text": "build something"}\n')
                    resp = json.loads(reader.readline())
                    self.assertIsNone(resp["lang"])
                    self.assertIsNone(resp["lang_prob"])
                    self.assertIsNone(resp["type"])
                    self.assertIsNone(resp["type_prob"])
                    self.assertEqual(resp["threshold"], 0.8)
                    self.assertFalse(resp["trigger"])
            finally:
                t.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
