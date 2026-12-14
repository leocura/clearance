"""Shared inference/export helpers for clearance (numpy + stdlib only)."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

VALID_LANGS = ("eng", "por")
VALID_TYPES = ("code", "doc", "legal")
_WORD_RE = re.compile(r"(?u)\b\w\w+\b")
_WS_RE = re.compile(r"\s\s+")


def validate_prompt_record(record: object, line_num: int) -> dict[str, object]:
    """Validate one multi-axis prompt record and return normalized dict."""
    if not isinstance(record, dict):
        raise ValueError(f"Line {line_num}: expected JSON object")
    text = record.get("text")
    label = record.get("label")
    lang = record.get("lang")
    ptype = record.get("type")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Line {line_num}: 'text' must be a non-empty string")
    if isinstance(label, bool) or label not in (0, 1):
        raise ValueError(f"Line {line_num}: 'label' must be 0 or 1, got {label!r}")
    if lang not in VALID_LANGS:
        raise ValueError(f"Line {line_num}: 'lang' must be one of {VALID_LANGS}, got {lang!r}")
    if ptype not in VALID_TYPES:
        raise ValueError(f"Line {line_num}: 'type' must be one of {VALID_TYPES}, got {ptype!r}")
    return {"text": text, "label": int(label), "lang": lang, "type": ptype}


def load_prompt_records(
    path: Path, *, allow_blank: bool = False
) -> tuple[list[dict[str, object]], int]:
    """Load, validate, and deduplicate multi-axis JSONL prompt records."""
    records: list[dict[str, object]] = []
    seen: dict[str, tuple[int, str, str]] = {}
    duplicates = 0
    with path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                if allow_blank:
                    continue
                raise ValueError(f"Line {line_num}: blank line is not allowed in {path.name}")
            try:
                raw_obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_num}: invalid JSON ({exc})") from exc
            rec = validate_prompt_record(raw_obj, line_num)
            norm = " ".join(str(rec["text"]).strip().split())
            sig = (int(rec["label"]), str(rec["lang"]), str(rec["type"]))
            if norm in seen:
                if seen[norm] != sig:
                    raise ValueError(
                        f"Line {line_num}: conflicting metadata for duplicate prompt {norm!r} "
                        f"({seen[norm]} vs {sig})"
                    )
                duplicates += 1
                continue
            seen[norm] = sig
            records.append(rec)
    if not records:
        raise ValueError(f"No records found in {path}")
    return records, duplicates


def summarize_prompt_distribution(records: list[dict[str, object]]) -> dict[str, object]:
    """Return counts by label, lang, type, and (lang, type, label) slices."""
    by_lang = Counter(str(r["lang"]) for r in records)
    by_type = Counter(str(r["type"]) for r in records)
    by_label = Counter(int(r["label"]) for r in records)
    by_slice = Counter(f"{r['lang']}/{r['type']}/{r['label']}" for r in records)
    return {
        "total": len(records),
        "by_label": dict(sorted(by_label.items())),
        "by_lang": dict(sorted(by_lang.items())),
        "by_type": dict(sorted(by_type.items())),
        "by_slice": dict(sorted(by_slice.items())),
    }


def apply_pooling(
    last_hidden_state: np.ndarray, attention_mask: np.ndarray, pooling: str
) -> np.ndarray:
    """Apply pooling and optional L2 normalization to token embeddings."""
    import numpy as np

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


class TfidfLinearHead:
    """Pure-NumPy TF-IDF (+ optional FeatureUnion) + LogisticRegression classifier."""

    def __init__(self, spec: dict[str, object]) -> None:
        import numpy as np

        self.classes: list[str] = [str(c) for c in spec["classes"]]  # type: ignore[index]
        self.coef = np.asarray(spec["coef"], dtype=np.float64)
        self.intercept = np.asarray(spec["intercept"], dtype=np.float64)
        raw_vecs = spec.get("vectorizers")
        if raw_vecs is None:
            raw_vecs = [spec]
        self.vectorizers: list[dict[str, object]] = []
        for vec in raw_vecs:  # type: ignore[union-attr]
            self.vectorizers.append(
                {
                    "analyzer": str(vec["analyzer"]),
                    "ngram_range": tuple(int(x) for x in vec["ngram_range"]),
                    "lowercase": bool(vec.get("lowercase", True)),
                    "sublinear_tf": bool(vec.get("sublinear_tf", True)),
                    "vocab": {str(k): int(v) for k, v in vec["vocab"].items()},
                    "idf": np.asarray(vec["idf"], dtype=np.float64),
                }
            )

    @classmethod
    def from_file(cls, path: Path) -> TfidfLinearHead:
        """Load a serialized TF-IDF linear head from JSON."""
        return cls(json.loads(path.read_text(encoding="utf-8")))

    @staticmethod
    def _extract_ngrams(text: str, analyzer: str, min_n: int, max_n: int) -> list[str]:
        if analyzer == "word":
            tokens = _WORD_RE.findall(text)
            grams: list[str] = []
            for n in range(min_n, max_n + 1):
                if n == 1:
                    grams.extend(tokens)
                else:
                    grams.extend(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
            return grams
        if analyzer == "char_wb":
            normalized = _WS_RE.sub(" ", text)
            grams = []
            for word in normalized.split():
                padded = f" {word} "
                length = len(padded)
                for n in range(min_n, min(max_n, length) + 1):
                    for i in range(length - n + 1):
                        grams.append(padded[i : i + n])
            return grams
        raise ValueError(f"Unsupported TF-IDF analyzer: {analyzer!r}")

    def _transform_block(self, text: str, vec: dict[str, object]) -> np.ndarray:
        import numpy as np

        doc = text.lower() if vec["lowercase"] else text
        min_n, max_n = vec["ngram_range"]  # type: ignore[misc]
        grams = self._extract_ngrams(doc, str(vec["analyzer"]), min_n, max_n)
        vocab: dict[str, int] = vec["vocab"]  # type: ignore[assignment]
        idf: np.ndarray = vec["idf"]  # type: ignore[assignment]

        counts: dict[int, int] = {}
        for g in grams:
            idx = vocab.get(g)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1

        out = np.zeros(len(vocab), dtype=np.float64)
        if counts:
            idxs = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
            vals = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
            if vec["sublinear_tf"]:
                vals = 1.0 + np.log(vals)
            vals *= idf[idxs]
            norm = float(np.linalg.norm(vals))
            if norm > 0.0:
                vals /= norm
            out[idxs] = vals
        return out

    def predict_proba(self, text: str) -> np.ndarray:
        """Return class probability vector aligned with self.classes."""
        import numpy as np

        blocks = [self._transform_block(text, vec) for vec in self.vectorizers]
        features = blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
        logits = self.coef @ features + self.intercept
        if len(self.classes) == 2 and logits.shape[0] == 1:
            z = float(logits[0])
            p1 = 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))
            return np.asarray([1.0 - p1, p1], dtype=np.float64)
        shifted = logits - np.max(logits)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals)

    def predict(self, text: str) -> tuple[str, float]:
        """Return (predicted_class, probability)."""
        import numpy as np

        probs = self.predict_proba(text)
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx])
