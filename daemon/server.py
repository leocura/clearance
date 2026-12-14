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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from clearance_common import (  # noqa: E402
    TfidfLinearHead,
    apply_pooling,
    default_socket_path,
)

MAX_LINE_BYTES = 65536
MAX_TEXT_CHARS = 8192


def sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


class ClearanceModel:
    """Loaded multi-axis bundle: TF-IDF lang/type heads + INT8 ONNX vague detector."""

    def __init__(self, model_dir: Path) -> None:
        onnx_path = model_dir / "model_quantized.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        head_path = model_dir / "head.json"
        lang_head_path = model_dir / "lang_head.json"
        type_head_path = model_dir / "type_head.json"

        for path in (onnx_path, tokenizer_path, head_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing model artifact: {path}")

        head = json.loads(head_path.read_text(encoding="utf-8"))
        self.coef = np.asarray(head["coef"], dtype=np.float64)
        self.intercept = float(head["intercept"])
        self.threshold = float(head["threshold"])
        raw_tbt = head.get("thresholds_by_type") or {}
        self.thresholds_by_type: dict[str, float] = (
            {str(k): float(v) for k, v in raw_tbt.items()}
            if isinstance(raw_tbt, dict)
            else {}
        )
        self.prefix = str(head.get("prefix", ""))
        self.pooling = str(head["pooling"])
        max_length = int(head.get("max_length", 512))

        self.lang_head: TfidfLinearHead | None = (
            TfidfLinearHead.from_file(lang_head_path) if lang_head_path.is_file() else None
        )
        self.type_head: TfidfLinearHead | None = (
            TfidfLinearHead.from_file(type_head_path) if type_head_path.is_file() else None
        )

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

    def predict(self, text: str) -> dict[str, Any]:
        """Score a prompt across lang, type, and vague axes."""
        t0 = time.perf_counter()
        bounded_text = text[:MAX_TEXT_CHARS]

        pred_lang: str | None = None
        lang_prob: float | None = None
        if self.lang_head is not None:
            pred_lang, lang_prob = self.lang_head.predict(bounded_text)

        pred_type: str | None = None
        type_prob: float | None = None
        if self.type_head is not None:
            pred_type, type_prob = self.type_head.predict(bounded_text)

        enc = self.tokenizer.encode(f"{self.prefix}{bounded_text}")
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
        active_threshold = (
            self.thresholds_by_type.get(pred_type, self.threshold)
            if pred_type is not None
            else self.threshold
        )
        trigger = prob >= active_threshold
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "prob": prob,
            "trigger": trigger,
            "threshold": active_threshold,
            "lang": pred_lang,
            "lang_prob": lang_prob,
            "type": pred_type,
            "type_prob": type_prob,
            "latency_ms": latency_ms,
        }


def default_model_dir() -> Path:
    env_dir = os.environ.get("CLEARANCE_MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".local" / "share" / "clearance" / "model"


def handle_connection(conn: socket.socket, model: ClearanceModel) -> None:
    """Process newline-delimited JSON requests on a single client connection."""
    conn.settimeout(0.5)
    try:
        with conn, conn.makefile("r", encoding="utf-8", errors="replace") as reader:
            while True:
                raw_line = reader.readline(MAX_LINE_BYTES + 1)
                if not raw_line:
                    break
                if len(raw_line) > MAX_LINE_BYTES:
                    response = {"error": f"Request exceeds {MAX_LINE_BYTES} byte limit"}
                    conn.sendall((json.dumps(response) + "\n").encode("utf-8"))
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload: Any = json.loads(line)
                    if not isinstance(payload, dict) or not isinstance(
                        payload.get("text"), str
                    ):
                        raise ValueError("Request must be a JSON object with string 'text'")
                    result = model.predict(payload["text"])
                    lang_prob = result.get("lang_prob")
                    type_prob = result.get("type_prob")
                    response = {
                        "prob": round(float(result["prob"]), 6),
                        "trigger": bool(result["trigger"]),
                        "threshold": round(float(result["threshold"]), 4),
                        "lang": result.get("lang"),
                        "lang_prob": (
                            round(float(lang_prob), 6) if lang_prob is not None else None
                        ),
                        "type": result.get("type"),
                        "type_prob": (
                            round(float(type_prob), 6) if type_prob is not None else None
                        ),
                        "latency_ms": round(float(result["latency_ms"]), 3),
                    }
                except Exception as exc:
                    response = {"error": str(exc)}
                conn.sendall((json.dumps(response) + "\n").encode("utf-8"))
    except OSError as exc:
        print(f"client connection error: {exc}", file=sys.stderr, flush=True)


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
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="clearance") as pool:
            while running:
                try:
                    conn, _ = server_sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    if not running:
                        break
                    raise
                pool.submit(handle_connection, conn, model)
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
