# Clearance

Local SetFit-based vague-prompt detector wired into an `agy` `PreInvocation` hook, with offline training/export and a slim INT8 ONNX Unix-socket inference daemon.

## Architecture

- **Offline Trainer** (`trainer/train.py`, `trainer/export.py`, `.venv-train/`): Fine-tunes `BAAI/bge-small-en-v1.5` with SetFit, sweeps thresholds, exports dynamic INT8 ONNX + `tokenizer.json` + `head.json`, and verifies numerical parity against PyTorch.
- **Warm Inference Daemon** (`daemon/server.py`, `.venv-runtime/`): `systemd --user` service (`clearance.service`) serving predictions over `$XDG_RUNTIME_DIR/clearance.sock` using only `onnxruntime`, `tokenizers`, and `numpy`.
- **Stdlib `agy` Hook** (`hook/clearance_hook.py`, `~/.gemini/config/hooks.json`): Zero-dependency `PreInvocation` hook that gates on `invocationNum == 0` + per-conversation dedup, applies a regex fast-path, queries the daemon with a 500ms fail-open timeout, logs decisions to `~/.local/state/clearance/decisions.jsonl`, and injects a `/grill-me` clarification instruction when triggered.

## Active-Learning & Retrain Loop

### 1. Review Logged Decisions

Inspect recent hook scores in `~/.local/state/clearance/decisions.jsonl`:

```bash
tail -n 30 ~/.local/state/clearance/decisions.jsonl
```

Each line records:
- `ts`: UTC ISO-8601 timestamp
- `prompt`: User prompt text
- `prob`: Predicted probability of being underspecified (`label: 1`)
- `triggered`: Whether the `/grill-me` system message was injected

### 2. Append Corrected Examples to `prompts.jsonl`

Add misclassified or borderline prompts to `/home/leocura/Projects/clearance/prompts.jsonl`, one JSON object per line:

- `label: 1` — vague / underspecified prompt (should trigger `/grill-me`)
- `label: 0` — clear / actionable prompt (should skip)

Example:

```json
{"text": "build a billing dashboard", "label": 1}
{"text": "add a --dry-run flag to scripts/retrain.sh that prints the plan without modifying files", "label": 0}
```

### 3. Retrain, Verify Parity, Swap & Restart

Run the single retrain script from the repository root:

```bash
cd /home/leocura/Projects/clearance
./scripts/retrain.sh
```

What `scripts/retrain.sh` does:
1. **Validates `prompts.jsonl`**: checks line-by-line JSON, schema (`text` non-empty string, `label` in `{0, 1}`), minimum dataset size (`>= 20`), minimum per-class count (`>= 5`), and class balance (`>= 20%` minority ratio).
2. **Trains** the SetFit model via `.venv-train/bin/python trainer/train.py`.
3. **Exports & verifies parity** into a temporary staging directory via `.venv-train/bin/python trainer/export.py` (aborts before touching the live model if parity fails).
4. **Atomically swaps** `model_quantized.onnx`, `tokenizer.json`, and `head.json` into `~/.local/share/clearance/model/`.
5. **Restarts `clearance.service`**, runs a Unix-socket smoke test, and prints/saves **minimodel card** metadata to `trainer/.build/model_card.json`.

Optional flags:
- `--threshold FLOAT`: override the decision threshold in `head.json`
- `--skip-restart`: skip `systemctl --user restart clearance.service` and the socket smoke test
- `--prompts PATH`: use an alternate JSONL dataset path
- `--model-dir PATH`: use an alternate live model directory
