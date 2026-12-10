#!/usr/bin/env python3
"""Warm local Unix-domain socket inference daemon for clearance."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def apply_pooling(
    last_hidden_state: np.ndarray, attention_mask: np.ndarray, pooling: str
) -> np.ndarray:
    """Apply pooling and optional L2 normalization to token embeddings."""
    if pooling.startswith("cls"):
        emb = last_hidden_state[:, 0, :]
    elif pooling.startswith("mean"):
        mask = attention_mask[:, :, None].astype(np.float32)
        summed = np.sum(last_hidden_state * mask, axis=1)
        counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
        emb = summed / counts
    else:
        raise ValueError(f"Unsupported pooling mode: {pooling!r}")

    if pooling.endswith("_norm"):
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.clip(norms, a_min=1e-12, a_max=None)

    return emb


def sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


class ClearanceModel:
    """Loaded INT8 ONNX encoder + tokenizer + logistic regression head."""

    def __init__(self, model_dir: Path) -> None:
        onnx_path = model_dir / "model_quantized.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        head_path = model_dir / "head.json"

        for path in (onnx_path, tokenizer_path, head_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing model artifact: {path}")

        head = json.loads(head_path.read_text(encoding="utf-8"))
        self.coef = np.asarray(head["coef"], dtype=np.float64)
        self.intercept = float(head["intercept"])
        self.threshold = float(head["threshold"])
        self.prefix = str(head.get("prefix", ""))
        self.pooling = str(head["pooling"])
        max_length = int(head.get("max_length", 512))

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        # Warm up ONNX Runtime buffers before serving requests.
        self.predict("warmup")

    def predict(self, text: str) -> tuple[float, bool, float]:
        """Score a prompt and return (prob, trigger, latency_ms)."""
        t0 = time.perf_counter()
        enc = self.tokenizer.encode(f"{self.prefix}{text}")
        input_ids = np.asarray([enc.ids], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask], dtype=np.int64)
        (last_hidden,) = self.session.run(
            ["last_hidden_state"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )
        emb = apply_pooling(last_hidden, attention_mask, self.pooling)[0].astype(
            np.float64
        )
        logit = float(np.dot(self.coef, emb) + self.intercept)
        prob = sigmoid(logit)
        trigger = prob >= self.threshold
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return prob, trigger, latency_ms


def default_model_dir() -> Path:
    env_dir = os.environ.get("CLEARANCE_MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".local" / "share" / "clearance" / "model"


def default_socket_path() -> Path:
    env_sock = os.environ.get("CLEARANCE_SOCKET_PATH")
    if env_sock:
        return Path(env_sock).expanduser()
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return Path(runtime_dir) / "clearance.sock"


def handle_connection(conn: socket.socket, model: ClearanceModel) -> None:
    """Process newline-delimited JSON requests on a single client connection."""
    conn.settimeout(2.0)
    with conn:
        reader = conn.makefile("r", encoding="utf-8", errors="replace")
        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload: Any = json.loads(line)
                if not isinstance(payload, dict) or not isinstance(
                    payload.get("text"), str
                ):
                    raise ValueError("Request must be a JSON object with string 'text'")
                prob, trigger, latency_ms = model.predict(payload["text"])
                response = {
                    "prob": round(prob, 6),
                    "trigger": trigger,
                    "latency_ms": round(latency_ms, 3),
                }
            except Exception as exc:
                response = {"error": str(exc)}
            conn.sendall((json.dumps(response) + "\n").encode("utf-8"))


def serve(model_dir: Path, socket_path: Path) -> None:
    """Load the model once and serve inference requests over a Unix socket."""
    model = ClearanceModel(model_dir)
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists() or socket_path.is_socket():
        socket_path.unlink()

    running = True

    def _stop_handler(_signum: int, _frame: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server_sock.bind(str(socket_path))
        os.chmod(socket_path, 0o600)
        server_sock.listen(16)
        server_sock.settimeout(0.5)
        print(
            f"clearance daemon listening on {socket_path} (model={model_dir})",
            flush=True,
        )
        while running:
            try:
                conn, _ = server_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                if not running:
                    break
                raise
            try:
                handle_connection(conn, model)
            except OSError as exc:
                print(f"client connection error: {exc}", file=sys.stderr, flush=True)
    finally:
        server_sock.close()
        if socket_path.exists() or socket_path.is_socket():
            socket_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Clearance ONNX inference daemon.")
    parser.add_argument("--model-dir", type=Path, default=default_model_dir())
    parser.add_argument("--socket-path", type=Path, default=default_socket_path())
    args = parser.parse_args()
    serve(args.model_dir.expanduser(), args.socket_path.expanduser())


if __name__ == "__main__":
    main()
