# Clearance Implementation Plan

Build **clearance**, a local SetFit-based vague-prompt detector wired into an `agy` `PreInvocation` hook, with strict separation between offline training and minimal runtime inference.

## Current State

- **Workspace:** `/home/leocura/Projects/clearance/`
  - `prompts.jsonl` exists and contains **120** labeled English-only ASCII examples (`{"text": "...", "label": 0|1}`), balanced **60** vague (`label: 1`, trigger `/grill-me`) and **60** clear (`label: 0`, skip).
    - **Formatting issue found:** Line 41 currently contains 20 JSON objects concatenated on a single line (causing `json.loads` per line to fail with `JSONDecodeError: Extra data`). Must be normalized to 120 one-object-per-line records in Phase 1.
  - `general_idea` exists as reference notes.
  - No `trainer/`, `daemon/`, `hook/`, `scripts/`, or virtual environments exist yet.
- **Backbone Decision:** Because `prompts.jsonl` is 100% English-only ASCII (`non_ascii_rows: 0`), lock in **`BAAI/bge-small-en-v1.5`** (no `"query: "` prefix needed).
- **Hook Target:** `~/.gemini/config/hooks.json` does not exist yet. Per `agy` `PreInvocation` contract, output must use `{"injectSteps": [{"systemMessage": {"systemMessage": "..."}}]}` and `hooks.json` must use a flat handler list with an absolute command path and non-zero `timeout`.
- **System Python:** `/usr/bin/python3` is Python 3.14.8; Phase 1 should verify wheel compatibility for `torch`/`setfit`/`onnxruntime` (or use a compatible Python version such as 3.11/3.12 via `uv` or system packages if 3.14 wheels are unavailable).

## Important File Paths

- Dataset: `/home/leocura/Projects/clearance/prompts.jsonl`
- Plan: `/home/leocura/Projects/clearance/plan.md`
- Offline Trainer:
  - `/home/leocura/Projects/clearance/.venv-train/`
  - `/home/leocura/Projects/clearance/trainer/train.py`
  - `/home/leocura/Projects/clearance/trainer/export.py`
- Exported Model Bundle:
  - `~/.local/share/clearance/model/model_quantized.onnx`
  - `~/.local/share/clearance/model/tokenizer.json`
  - `~/.local/share/clearance/model/head.json`
- Warm Inference Daemon:
  - `/home/leocura/Projects/clearance/.venv-runtime/`
  - `/home/leocura/Projects/clearance/daemon/server.py`
  - `/home/leocura/Projects/clearance/daemon/clearance.service`
  - `/home/leocura/Projects/clearance/daemon/install_service.sh`
  - Socket: `$XDG_RUNTIME_DIR/clearance.sock`
- `agy` Hook & State:
  - `/home/leocura/Projects/clearance/hook/clearance_hook.py`
  - `~/.gemini/config/hooks.json`
  - `~/.local/state/clearance/decisions.jsonl`
- Retrain Loop:
  - `/home/leocura/Projects/clearance/scripts/retrain.sh`

---

## Phase 1: Dataset Normalization, Training Environment & SetFit Baseline

**Goal:** Fix `prompts.jsonl` formatting, create the isolated offline training venv, and train/evaluate the SetFit baseline on a deterministic 80/20 stratified split.

- [x] Normalize `/home/leocura/Projects/clearance/prompts.jsonl` using `json.JSONDecoder.raw_decode` so all 120 objects sit on individual lines, and verify schema (`text` str, `label` in `{0, 1}`, 60/60 balance).
- [x] Create isolated `.venv-train` in `/home/leocura/Projects/clearance/.venv-train` with `setfit`, `sentence-transformers`, `scikit-learn`, `onnxruntime`, and `optimum[onnxruntime]`.
- [x] Implement `/home/leocura/Projects/clearance/trainer/train.py`:
  - Deterministic stratified 80/20 split (`random_state=42` -> 96 train / 24 eval) and persist the eval split (e.g. `trainer/.build/eval.jsonl`) for Phase 2 parity testing.
  - Fine-tune `BAAI/bge-small-en-v1.5` with SetFit (`num_iterations=20`, `num_epochs=1`) and `LogisticRegression` head.
  - Sweep decision thresholds (`0.50` to `0.90` in `0.05` steps) on the held-out eval split, print precision/recall/F1 table, and select a precision-first default threshold in `[0.70, 0.80]`.
  - Save the trained SetFit model to `trainer/.build/setfit-model/`.

**Verification:**
```bash
cd /home/leocura/Projects/clearance
python3 -c 'import json; rows=[json.loads(l) for l in open("prompts.jsonl")]; assert len(rows)==120 and sum(r["label"] for r in rows)==60'
.venv-train/bin/python trainer/train.py --prompts prompts.jsonl --out-dir trainer/.build
```
Confirm 120 valid JSONL lines, training completes cleanly, and the threshold sweep table is printed with chosen threshold in `0.70–0.80`.

---

## Phase 2: INT8 ONNX Export, Artifact Bundle & Parity Verification

**Goal:** Export the fine-tuned encoder to dynamic INT8 ONNX, package the 3-file runtime bundle, and verify numerical parity against PyTorch SetFit.

- [x] Implement `/home/leocura/Projects/clearance/trainer/export.py`:
  - Export the fine-tuned `BAAI/bge-small-en-v1.5` encoder from `trainer/.build/setfit-model/` to ONNX and apply dynamic INT8 quantization (`model_quantized.onnx`).
  - Save `tokenizer.json` from the Hugging Face tokenizer.
  - Extract `LogisticRegression` parameters and metadata into `head.json`: `coef`, `intercept`, `threshold`, `prefix` (`""`), `pooling` (check whether `BAAI/bge-small-en-v1.5` applies L2 normalization after mean pooling in `sentence-transformers` and record `"mean_norm"` or `"mean"` accordingly), `backbone` (`"BAAI/bge-small-en-v1.5"`), `positive_label` (`1`).
  - Write the 3-file bundle (`model_quantized.onnx`, `tokenizer.json`, `head.json`) to `~/.local/share/clearance/model/`.
- [x] Add parity verification in `trainer/export.py` (or `--verify` step):
  - Load the 3 exported files with `onnxruntime` + `tokenizers` + `numpy`.
  - Run mean pooling (+ L2 normalization if used by the SentenceTransformer pipeline) and `sigmoid(dot(w, emb) + b)` across all 24 prompts in `trainer/.build/eval.jsonl`.
  - Assert `max(abs(onnx_fp32_prob - pytorch_setfit_prob)) < 1e-3` and `max(abs(onnx_int8_prob - pytorch_setfit_prob)) < 2e-2` with `0` decision flips at the active threshold.

**Verification:**
```bash
cd /home/leocura/Projects/clearance
.venv-train/bin/python trainer/export.py --model-dir trainer/.build/setfit-model --eval-path trainer/.build/eval.jsonl --out-dir ~/.local/share/clearance/model
ls -lh ~/.local/share/clearance/model/
```
Confirm only `model_quantized.onnx`, `tokenizer.json`, and `head.json` are in `~/.local/share/clearance/model/` and the parity assertions pass (`FP32 < 1e-3`, `INT8 < 2e-2`, `0` threshold flips).

---

## Phase 3: Warm Local Inference Daemon & `systemd --user` Service

**Goal:** Build the slim runtime venv, Unix-domain socket inference server, and `systemd --user` service unit.

- [x] Create `/home/leocura/Projects/clearance/.venv-runtime` with only `onnxruntime`, `tokenizers`, and `numpy` (verify `torch`, `transformers`, and `scikit-learn` are NOT installed).
- [x] Implement `/home/leocura/Projects/clearance/daemon/server.py`:
  - Load `model_quantized.onnx`, `tokenizer.json`, and `head.json` once at startup from `~/.local/share/clearance/model/` (configurable via `CLEARANCE_MODEL_DIR` / `--model-dir`).
  - Bind Unix-domain socket at `$XDG_RUNTIME_DIR/clearance.sock` (cleaning up stale socket on startup and handling `SIGINT`/`SIGTERM`).
  - Handle newline-delimited JSON requests: `{"text": "..."}` -> `{"prob": <float>, "trigger": <bool>, "latency_ms": <float>}\n`.
- [x] Create `/home/leocura/Projects/clearance/daemon/clearance.service` (`systemd --user` unit pointing to `.venv-runtime/bin/python` and `daemon/server.py`, `Restart=on-failure`) and `/home/leocura/Projects/clearance/daemon/install_service.sh` to symlink/copy the unit, `systemctl --user daemon-reload`, and enable/start `clearance.service`.

**Verification:**
```bash
cd /home/leocura/Projects/clearance
.venv-runtime/bin/python -c 'import onnxruntime, tokenizers, numpy'
bash daemon/install_service.sh
systemctl --user status clearance.service --no-pager
python3 -c 'import os, socket, json; s=socket.socket(socket.AF_UNIX); s.connect(os.environ["XDG_RUNTIME_DIR"]+"/clearance.sock"); s.sendall(b"{\"text\": \"build an admin panel\"}\n"); print(s.recv(4096).decode())'
```
Confirm the daemon responds with valid JSON containing `prob`, `trigger: true`, and low `latency_ms` (<20 ms).

---

## Phase 4: Stdlib-Only `agy` `PreInvocation` Hook & Registration

**Goal:** Implement the zero-dependency `PreInvocation` hook with Stage 1 regex fast-path, Stage 2 daemon query with fail-open timeout, decision logging, and `~/.gemini/config/hooks.json` registration.

- [x] Implement `/home/leocura/Projects/clearance/hook/clearance_hook.py` using Python stdlib only (`json`, `re`, `socket`, `hashlib`, `pathlib`, `tempfile`, `os`, `sys`, `time`):
  - Parse stdin JSON (`invocationNum`, `conversationId`, `lastUserInput`).
  - Gate strictly on `invocationNum == 0` and per-`conversationId` dedup marker file (e.g. in `$XDG_RUNTIME_DIR/clearance-seen/` or `tempfile.gettempdir()`) so it fires at most once per chat.
  - **Stage 1 (regex fast-path):** immediately return `{}` for slash commands (`^/`), explicit opt-outs (`just build`, `skip grill`, `no questions`, etc.), stack traces/code blocks (```` ``` ````, `Traceback`), file paths, and 1-word replies.
  - **Stage 2 (daemon query):** connect to `$XDG_RUNTIME_DIR/clearance.sock` with a `500ms` (`0.5s`) timeout; fail open (`{}`) on missing socket, connection error, timeout, or malformed response.
  - Append scored decisions (`ts`, `prompt`, `prob`, `triggered`) to `~/.local/state/clearance/decisions.jsonl`.
  - When `triggered` is true, output `{"injectSteps": [{"systemMessage": {"systemMessage": "..."}}]}` instructing the model to run a `/grill-me` style clarification interview before executing.
- [x] Register the hook in `~/.gemini/config/hooks.json` under `PreInvocation` using the absolute path `/home/leocura/Projects/clearance/hook/clearance_hook.py` and `"timeout": 15`.

**Verification:**
```bash
# 1. Stage 1 skip (slash command / opt-out)
echo '{"invocationNum":0,"conversationId":"test-1","lastUserInput":"/plan build auth"}' | /usr/bin/python3 /home/leocura/Projects/clearance/hook/clearance_hook.py
# 2. Stage 2 vague prompt trigger
echo '{"invocationNum":0,"conversationId":"test-2","lastUserInput":"build a billing dashboard"}' | /usr/bin/python3 /home/leocura/Projects/clearance/hook/clearance_hook.py
# 3. Dedup / invocationNum != 0 skip
echo '{"invocationNum":1,"conversationId":"test-2","lastUserInput":"build a billing dashboard"}' | /usr/bin/python3 /home/leocura/Projects/clearance/hook/clearance_hook.py
# 4. Fail-open test (override XDG_RUNTIME_DIR to empty dir)
XDG_RUNTIME_DIR=/tmp/empty-clearance-test echo '{"invocationNum":0,"conversationId":"test-3","lastUserInput":"build a billing dashboard"}' | /usr/bin/python3 /home/leocura/Projects/clearance/hook/clearance_hook.py
```
Confirm `{}` for steps 1, 3, and 4, `injectSteps` JSON for step 2, and new entries in `~/.local/state/clearance/decisions.jsonl`.

---

## Phase 5: Retrain & Active-Learning Loop

**Goal:** Provide a single repeatable command to retrain from updated `prompts.jsonl`, re-export artifacts, verify parity, and restart `clearance.service`.

- [x] Implement `/home/leocura/Projects/clearance/scripts/retrain.sh` (`set -euo pipefail`):
  - Validate `prompts.jsonl` line-by-line JSON and label distribution.
  - Run `.venv-train/bin/python trainer/train.py`.
  - Run `.venv-train/bin/python trainer/export.py` (including parity checks `FP32 < 1e-3` and `INT8 < 2e-2`).
  - Restart `systemctl --user restart clearance.service` and run a socket smoke test.
- [x] Add a brief `README.md` in `/home/leocura/Projects/clearance/README.md` documenting how to review `~/.local/state/clearance/decisions.jsonl`, append corrected examples to `prompts.jsonl`, and run `./scripts/retrain.sh`.

**Verification:**
```bash
cd /home/leocura/Projects/clearance
bash scripts/retrain.sh
```
Confirm end-to-end retrain, parity pass, `clearance.service` active, and socket smoke test pass.
