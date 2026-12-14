#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PROMPTS_PATH="${REPO_ROOT}/prompts.jsonl"
EVAL_PATH=""
BUILD_DIR="${REPO_ROOT}/trainer/.build"
MODEL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/clearance/model"
TRAIN_PYTHON="${REPO_ROOT}/.venv-train/bin/python"
THRESHOLD_OVERRIDE=""
SKIP_RESTART=0

usage() {
  cat <<'EOF'
Usage: scripts/retrain.sh [OPTIONS]

Validate prompts.jsonl, retrain the multi-axis models (lang, type, vague), export
the 5-artifact bundle to a staging directory, verify numerical parity on all axes,
atomically swap into the live model dir, emit minimodel card metadata, and restart
clearance.service.

Options:
  --prompts PATH       Path to labeled JSONL dataset (default: prompts.jsonl)
  --eval PATH          Path to fixed holdout JSONL (default: eval.jsonl when present)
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
    --eval)
      [[ $# -ge 2 ]] || { echo "Error: --eval requires a value" >&2; exit 2; }
      EVAL_PATH="$2"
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

if [[ -z "${EVAL_PATH}" && "${PROMPTS_PATH}" == "${REPO_ROOT}/prompts.jsonl" && -f "${REPO_ROOT}/eval.jsonl" ]]; then
  EVAL_PATH="${REPO_ROOT}/eval.jsonl"
fi

if [[ -n "${EVAL_PATH}" && ! -f "${EVAL_PATH}" ]]; then
  echo "Error: eval file not found at ${EVAL_PATH}" >&2
  exit 1
fi

echo "==> [1/5] Validating dataset: ${PROMPTS_PATH}"
DATASET_STATS="$("${TRAIN_PYTHON}" - "${PROMPTS_PATH}" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from clearance_common import (
    VALID_LANGS,
    VALID_TYPES,
    load_prompt_records,
    summarize_prompt_distribution,
)

path = Path(sys.argv[1])
records, duplicates = load_prompt_records(path, allow_blank=False)
summary = summarize_prompt_distribution(records)
total = summary["total"]
pos = summary["by_label"].get(1, 0)
neg = summary["by_label"].get(0, 0)

if total < 20:
    raise ValueError(f"Dataset too small: {total} rows (minimum 20 required)")
if pos < 5 or neg < 5:
    raise ValueError(f"Insufficient class counts: pos={pos}, neg={neg} (minimum 5 per class)")
minority_ratio = min(pos, neg) / total
if minority_ratio < 0.20:
    raise ValueError(
        f"Severe class imbalance: pos={pos}, neg={neg} (minority ratio {minority_ratio:.2%} < 20%)"
    )

missing_langs = [l for l in VALID_LANGS if summary["by_lang"].get(l, 0) == 0]
missing_types = [t for t in VALID_TYPES if summary["by_type"].get(t, 0) == 0]
if missing_langs:
    raise ValueError(f"Missing required lang classes: {missing_langs}")
if missing_types:
    raise ValueError(f"Missing required type classes: {missing_types}")

print(json.dumps({
    "total": total,
    "pos": pos,
    "neg": neg,
    "pos_ratio": round(pos / total, 4),
    "duplicates": duplicates,
    "by_lang": summary["by_lang"],
    "by_type": summary["by_type"],
    "by_slice": summary["by_slice"],
}, ensure_ascii=False))
PY
)"
echo "Dataset OK: ${DATASET_STATS}"

echo "==> [2/5] Training multi-axis models (lang, type, vague)"
TRAIN_SOURCE="${PROMPTS_PATH}"
if [[ "${PROMPTS_PATH}" == "${REPO_ROOT}/prompts.jsonl" && -f "${REPO_ROOT}/train.jsonl" && -n "${EVAL_PATH}" ]]; then
  USE_FIXED_TRAIN="$("${TRAIN_PYTHON}" - "${PROMPTS_PATH}" "${REPO_ROOT}/train.jsonl" "${EVAL_PATH}" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from clearance_common import load_prompt_records

def sigs(path: Path) -> set[tuple[str, int, str, str]]:
    recs, _ = load_prompt_records(path, allow_blank=True)
    return {(" ".join(str(r["text"]).split()), int(r["label"]), str(r["lang"]), str(r["type"])) for r in recs}

print("1" if sigs(Path(sys.argv[1])) == (sigs(Path(sys.argv[2])) | sigs(Path(sys.argv[3]))) else "0")
PY
)"
  if [[ "${USE_FIXED_TRAIN}" == "1" ]]; then
    TRAIN_SOURCE="${REPO_ROOT}/train.jsonl"
    echo "Using fixed split train.jsonl + eval.jsonl"
  fi
fi

TRAIN_ARGS=(
  --train "${TRAIN_SOURCE}"
  --out-dir "${BUILD_DIR}"
)
if [[ -n "${EVAL_PATH}" ]]; then
  TRAIN_ARGS+=(--eval "${EVAL_PATH}")
fi
"${TRAIN_PYTHON}" "${REPO_ROOT}/trainer/train.py" "${TRAIN_ARGS[@]}"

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

echo "==> [4/5] Parity passed; atomically swapping 5-artifact bundle into ${MODEL_DIR}"
for fname in model_quantized.onnx tokenizer.json head.json lang_head.json type_head.json; do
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

smoke_cases = [
    {
        "slice": "eng/code",
        "text": "build an admin panel for ops",
        "expected_lang": "eng",
        "expected_type": "code",
        "expected_trigger": True,
    },
    {
        "slice": "por/code",
        "text": "cria um painel administrativo pra equipe de operacoes",
        "expected_lang": "por",
        "expected_type": "code",
        "expected_trigger": True,
    },
    {
        "slice": "por/doc",
        "text": "lista todos os ônus reais ativos nessa matrícula em tabela markdown",
        "expected_lang": "por",
        "expected_type": "doc",
        "expected_trigger": False,
    },
    {
        "slice": "por/legal",
        "text": "revisa esse contrato de prestação de serviços pra mim por favor",
        "expected_lang": "por",
        "expected_type": "legal",
        "expected_trigger": True,
    },
]

def query_once(text: str) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(2.0)
        s.connect(sock_path)
        s.sendall((json.dumps({"text": text}) + "\n").encode("utf-8"))
        with s.makefile("r", encoding="utf-8") as reader:
            raw = reader.readline().strip()
        return json.loads(raw)

deadline = time.monotonic() + 10.0
last_err = None
first_resp = None
while time.monotonic() < deadline:
    if os.path.exists(sock_path):
        try:
            first_resp = query_once(smoke_cases[0]["text"])
            if "error" in first_resp:
                raise RuntimeError(first_resp["error"])
            break
        except Exception as exc:
            last_err = exc
    time.sleep(0.1)

if first_resp is None:
    raise RuntimeError(f"Socket smoke test failed on {sock_path} within 10s: {last_err}")

results = []
for idx, case in enumerate(smoke_cases):
    data = first_resp if idx == 0 else query_once(case["text"])
    assert "error" not in data, f"{case['slice']} returned error: {data}"
    assert isinstance(data.get("prob"), (int, float)), f"{case['slice']} invalid prob: {data}"
    assert isinstance(data.get("trigger"), bool), f"{case['slice']} invalid trigger: {data}"
    assert isinstance(data.get("threshold"), (int, float)), f"{case['slice']} invalid threshold: {data}"
    assert isinstance(data.get("lang_prob"), (int, float)), f"{case['slice']} invalid lang_prob: {data}"
    assert isinstance(data.get("type_prob"), (int, float)), f"{case['slice']} invalid type_prob: {data}"
    assert isinstance(data.get("latency_ms"), (int, float)), f"{case['slice']} invalid latency_ms: {data}"
    assert data.get("lang") == case["expected_lang"], (
        f"{case['slice']} expected lang={case['expected_lang']}, got {data.get('lang')}: {data}"
    )
    assert data.get("type") == case["expected_type"], (
        f"{case['slice']} expected type={case['expected_type']}, got {data.get('type')}: {data}"
    )
    assert data.get("trigger") is case["expected_trigger"], (
        f"{case['slice']} expected trigger={case['expected_trigger']}, got {data.get('trigger')}: {data}"
    )
    results.append({"slice": case["slice"], **data})

print(json.dumps({
    "cases": results,
    "max_latency_ms": max(r["latency_ms"] for r in results),
}, ensure_ascii=False))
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
for fname in (
    "model_quantized.onnx",
    "tokenizer.json",
    "head.json",
    "lang_head.json",
    "type_head.json",
):
    size = (model_dir / fname).stat().st_size
    artifacts[fname] = {"bytes": size, "mib": round(size / (1024 * 1024), 3)}
    total_bytes += size

card = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "backbone": head.get("backbone"),
    "prefix": head.get("prefix", ""),
    "pooling": head.get("pooling"),
    "max_length": head.get("max_length"),
    "threshold": active_threshold,
    "thresholds_by_type": head.get("thresholds_by_type", {}),
    "dataset": dataset_stats,
    "split": {
        "seed": train_metrics.get("seed"),
        "train_size": train_metrics.get("train_size"),
        "eval_size": train_metrics.get("eval_size"),
    },
    "eval_metrics_at_threshold": eval_at_thresh,
    "lexical": train_metrics.get("lexical", {}),
    "parity": {
        "fp32_max_abs_diff": export_metrics.get("fp32_max_abs_diff"),
        "fp32_mean_abs_diff": export_metrics.get("fp32_mean_abs_diff"),
        "int8_max_abs_diff": export_metrics.get("int8_max_abs_diff"),
        "int8_mean_abs_diff": export_metrics.get("int8_mean_abs_diff"),
        "int8_threshold_flips": export_metrics.get("int8_threshold_flips"),
        "int8_type_threshold_flips": export_metrics.get("int8_type_threshold_flips"),
        "lang": export_metrics.get("lang", {}).get("parity"),
        "type": export_metrics.get("type", {}).get("parity"),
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
