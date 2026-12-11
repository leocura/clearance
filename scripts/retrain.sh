#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PROMPTS_PATH="${REPO_ROOT}/prompts.jsonl"
BUILD_DIR="${REPO_ROOT}/trainer/.build"
MODEL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/clearance/model"
TRAIN_PYTHON="${REPO_ROOT}/.venv-train/bin/python"
THRESHOLD_OVERRIDE=""
SKIP_RESTART=0

usage() {
  cat <<'EOF'
Usage: scripts/retrain.sh [OPTIONS]

Validate prompts.jsonl, retrain the SetFit model, export INT8 ONNX to a staging
directory, verify numerical parity, atomically swap into the live model dir,
emit minimodel card metadata, and restart clearance.service.

Options:
  --prompts PATH       Path to labeled JSONL dataset (default: prompts.jsonl)
  --model-dir PATH     Live model bundle directory (default: ~/.local/share/clearance/model)
  --threshold FLOAT    Override decision threshold in head.json
  --skip-restart       Skip systemd service restart and socket smoke test
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prompts)
      [[ $# -ge 2 ]] || { echo "Error: --prompts requires a value" >&2; exit 2; }
      PROMPTS_PATH="$2"
      shift 2
      ;;
    --model-dir)
      [[ $# -ge 2 ]] || { echo "Error: --model-dir requires a value" >&2; exit 2; }
      MODEL_DIR="$2"
      shift 2
      ;;
    --threshold)
      [[ $# -ge 2 ]] || { echo "Error: --threshold requires a value" >&2; exit 2; }
      THRESHOLD_OVERRIDE="$2"
      shift 2
      ;;
    --skip-restart)
      SKIP_RESTART=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -x "${TRAIN_PYTHON}" ]]; then
  echo "Error: training venv python not found at ${TRAIN_PYTHON}" >&2
  exit 1
fi

if [[ ! -f "${PROMPTS_PATH}" ]]; then
  echo "Error: prompts file not found at ${PROMPTS_PATH}" >&2
  exit 1
fi

echo "==> [1/5] Validating dataset: ${PROMPTS_PATH}"
DATASET_STATS="$("${TRAIN_PYTHON}" - "${PROMPTS_PATH}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
total = 0
pos = 0
neg = 0
seen_texts = {}
duplicates = 0

with path.open("r", encoding="utf-8") as f:
    for line_num, raw_line in enumerate(f, start=1):
        line = raw_line.strip()
        if not line:
            raise ValueError(f"Line {line_num}: blank line is not allowed in prompts.jsonl")
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_num}: invalid JSON ({exc})") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Line {line_num}: expected JSON object")
        text = record.get("text")
        label = record.get("label")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Line {line_num}: 'text' must be a non-empty string")
        if label not in (0, 1) or isinstance(label, bool):
            raise ValueError(f"Line {line_num}: 'label' must be 0 or 1, got {label!r}")
        total += 1
        if label == 1:
            pos += 1
        else:
            neg += 1
        norm = " ".join(text.strip().split())
        if norm in seen_texts:
            if seen_texts[norm] != label:
                raise ValueError(
                    f"Line {line_num}: conflicting labels for duplicate prompt {norm!r} "
                    f"({seen_texts[norm]} vs {label})"
                )
            duplicates += 1
        seen_texts[norm] = label

if total < 20:
    raise ValueError(f"Dataset too small: {total} rows (minimum 20 required)")
if pos < 5 or neg < 5:
    raise ValueError(f"Insufficient class counts: pos={pos}, neg={neg} (minimum 5 per class)")
minority_ratio = min(pos, neg) / total
if minority_ratio < 0.20:
    raise ValueError(
        f"Severe class imbalance: pos={pos}, neg={neg} (minority ratio {minority_ratio:.2%} < 20%)"
    )

print(json.dumps({
    "total": total,
    "pos": pos,
    "neg": neg,
    "pos_ratio": round(pos / total, 4),
    "duplicates": duplicates,
}))
PY
)"
echo "Dataset OK: ${DATASET_STATS}"

echo "==> [2/5] Training SetFit model"
"${TRAIN_PYTHON}" "${REPO_ROOT}/trainer/train.py" \
  --prompts "${PROMPTS_PATH}" \
  --out-dir "${BUILD_DIR}"

mkdir -p "$(dirname "${MODEL_DIR}")"
STAGING_DIR="$(mktemp -d "${MODEL_DIR}.staging.XXXXXX")"
PREV_DIR=""
cleanup_all() {
  if [[ -n "${STAGING_DIR:-}" && -d "${STAGING_DIR}" ]]; then
    rm -rf "${STAGING_DIR}"
  fi
  if [[ -n "${PREV_DIR:-}" && -d "${PREV_DIR}" && ! -d "${MODEL_DIR}" ]]; then
    mv "${PREV_DIR}" "${MODEL_DIR}" || true
  fi
}
trap cleanup_all EXIT

echo "==> [3/5] Exporting INT8 ONNX & verifying parity in staging dir: ${STAGING_DIR}"
EXPORT_METRICS_PATH="${BUILD_DIR}/export_metrics.json"
EXPORT_ARGS=(
  --model-dir "${BUILD_DIR}/setfit-model"
  --eval-path "${BUILD_DIR}/eval.jsonl"
  --metrics-path "${BUILD_DIR}/train_metrics.json"
  --export-metrics-path "${EXPORT_METRICS_PATH}"
  --out-dir "${STAGING_DIR}"
)
if [[ -n "${THRESHOLD_OVERRIDE}" ]]; then
  EXPORT_ARGS+=(--threshold "${THRESHOLD_OVERRIDE}")
fi

"${TRAIN_PYTHON}" "${REPO_ROOT}/trainer/export.py" "${EXPORT_ARGS[@]}"

echo "==> [4/5] Parity passed; atomically swapping bundle directory into ${MODEL_DIR}"
for fname in model_quantized.onnx tokenizer.json head.json; do
  if [[ ! -f "${STAGING_DIR}/${fname}" ]]; then
    echo "Error: expected staged artifact missing: ${STAGING_DIR}/${fname}" >&2
    exit 1
  fi
done

if [[ -d "${MODEL_DIR}" ]]; then
  PREV_DIR="${MODEL_DIR}.prev.$$"
  rm -rf "${PREV_DIR}"
  mv "${MODEL_DIR}" "${PREV_DIR}"
fi
mv "${STAGING_DIR}" "${MODEL_DIR}"
STAGING_DIR=""
if [[ -n "${PREV_DIR}" && -d "${PREV_DIR}" ]]; then
  rm -rf "${PREV_DIR}"
  PREV_DIR=""
fi

SMOKE_JSON='{"skipped": true}'
if [[ "${SKIP_RESTART}" -eq 0 ]]; then
  echo "==> [5/5] Restarting clearance.service & running socket smoke test"
  systemctl --user restart clearance.service
  sleep 0.5
  if ! systemctl --user is-active --quiet clearance.service; then
    echo "Error: clearance.service failed to become active" >&2
    systemctl --user status clearance.service --no-pager >&2 || true
    exit 1
  fi

  SMOKE_JSON="$("${TRAIN_PYTHON}" - <<'PY'
import json
import os
import socket
import time

runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
sock_path = os.path.join(runtime_dir, "clearance.sock")
deadline = time.monotonic() + 5.0
last_err = None
while time.monotonic() < deadline:
    if os.path.exists(sock_path):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(2.0)
                s.connect(sock_path)
                s.sendall(b'{"text": "build an admin panel"}\n')
                raw = s.recv(4096).decode("utf-8").strip()
                data = json.loads(raw)
                assert isinstance(data.get("prob"), (int, float))
                assert isinstance(data.get("trigger"), bool)
                assert isinstance(data.get("latency_ms"), (int, float))
                print(json.dumps(data))
                raise SystemExit(0)
        except Exception as exc:
            last_err = exc
    time.sleep(0.1)
raise RuntimeError(f"Socket smoke test failed on {sock_path}: {last_err}")
PY
)"
  echo "Smoke test OK: ${SMOKE_JSON}"
else
  echo "==> [5/5] Skipping clearance.service restart (--skip-restart)"
fi

echo "==> Minimodel Card"
"${TRAIN_PYTHON}" - "${BUILD_DIR}" "${MODEL_DIR}" "${DATASET_STATS}" "${EXPORT_METRICS_PATH}" "${SMOKE_JSON}" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

build_dir = Path(sys.argv[1])
model_dir = Path(sys.argv[2])
dataset_stats = json.loads(sys.argv[3])
export_metrics = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
smoke = json.loads(sys.argv[5])

train_metrics = json.loads((build_dir / "train_metrics.json").read_text(encoding="utf-8"))
head = json.loads((model_dir / "head.json").read_text(encoding="utf-8"))

active_threshold = float(head["threshold"])
sweep = train_metrics.get("sweep", [])
eval_at_thresh = min(sweep, key=lambda r: abs(r["threshold"] - active_threshold)) if sweep else {}

artifacts = {}
total_bytes = 0
for fname in ("model_quantized.onnx", "tokenizer.json", "head.json"):
    size = (model_dir / fname).stat().st_size
    artifacts[fname] = {"bytes": size, "mib": round(size / (1024 * 1024), 3)}
    total_bytes += size

card = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "backbone": head.get("backbone"),
    "pooling": head.get("pooling"),
    "max_length": head.get("max_length"),
    "threshold": active_threshold,
    "dataset": dataset_stats,
    "split": {
        "seed": train_metrics.get("seed"),
        "train_size": train_metrics.get("train_size"),
        "eval_size": train_metrics.get("eval_size"),
    },
    "eval_metrics_at_threshold": eval_at_thresh,
    "parity": {
        "fp32_max_abs_diff": export_metrics.get("fp32_max_abs_diff"),
        "fp32_mean_abs_diff": export_metrics.get("fp32_mean_abs_diff"),
        "int8_max_abs_diff": export_metrics.get("int8_max_abs_diff"),
        "int8_mean_abs_diff": export_metrics.get("int8_mean_abs_diff"),
        "int8_threshold_flips": export_metrics.get("int8_threshold_flips"),
    },
    "artifacts": {
        "dir": str(model_dir),
        "total_mib": round(total_bytes / (1024 * 1024), 3),
        "files": artifacts,
    },
    "smoke_test": smoke,
}

card_path = build_dir / "model_card.json"
card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

print(json.dumps(card, indent=2))
print(f"\nSaved minimodel card metadata to {card_path}")
PY
