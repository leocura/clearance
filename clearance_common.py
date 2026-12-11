"""Shared inference/export helpers for clearance (numpy + stdlib only)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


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


def default_socket_path() -> Path:
    """Resolve the clearance Unix socket path from env or XDG_RUNTIME_DIR."""
    env_sock = os.environ.get("CLEARANCE_SOCKET_PATH")
    if env_sock:
        return Path(env_sock).expanduser()
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return Path(runtime_dir) / "clearance.sock"
