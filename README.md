# Clearance

Local multi-axis vague-prompt detector (`lang`, `type`, `vague`) and staged-implementation workflow wired into `agy` `PreInvocation` and `SessionStart` hooks, with offline training/export and a slim INT8 ONNX + pure-NumPy TF-IDF Unix-socket inference daemon.

## Architecture

- **Offline Trainer** (`trainer/train.py`, `trainer/export.py`, `.venv-train/`):
  - Trains two lightweight TF-IDF + `LogisticRegression` heads: `lang` (`eng`, `por`) and `type` (`code`, `doc`, `legal`).
  - Fine-tunes `intfloat/multilingual-e5-small` (with automatic `"query: "` prefix) using SetFit for `vague` (`0` clear, `1` underspecified), sweeps global and per-`type` thresholds (`thresholds_by_type`), exports dynamic INT8 ONNX + `tokenizer.json` + `head.json` + `lang_head.json` + `type_head.json` (**5 artifacts**), and verifies numerical parity across all 3 axes.
- **Warm Inference Daemon** (`daemon/server.py`, `.venv-runtime/`):
  - `systemd --user` service (`clearance.service`) serving predictions over `$XDG_RUNTIME_DIR/clearance.sock` using only `onnxruntime`, `tokenizers`, and `numpy` (reusing `TfidfLinearHead` from `clearance_common.py`).
  - Applies `thresholds_by_type.get(pred_type, threshold)` when `type` is predicted, with graceful fallback if a legacy 3-artifact v1 bundle is loaded.
- **Stdlib `agy` Hooks** (`hook/clearance_hook.py`, `hook/staged_plan_hook.py`, `hook/plan_state.py`, `~/.gemini/config/hooks.json`):
  - **Shared Plan State** (`hook/plan_state.py`): Zero-dependency stdlib module that discovers `plan.md` / `PLAN.md` across `cwd` (priority) and `workspacePaths`, ignores fenced markdown code blocks (` ``` ` / `~~~`), and extracts active/completed state, task counts, and `next_phase`.
  - **`SessionStart` Staged-Plan Hook** (`hook/staged_plan_hook.py`): Injects once-per-chat staged-planning policy when no active `plan.md` exists (coordinating with `/grill-me`), or phase-resume instructions with `next_phase` and remaining task counts when an active `plan.md` is detected.
  - **`PreInvocation` `/grill-me` Hook** (`hook/clearance_hook.py`): Zero-dependency `PreInvocation` hook that gates on `invocationNum == 0` + per-conversation dedup, applies a Stage 1 regex fast-path (including PT-BR opt-outs, while letting document extensions `.pdf`, `.doc`, `.docx`, `.xls`, `.xlsx`, `.csv` through to the classifier), bypasses the daemon on active-plan continuation requests, queries the daemon with a 500ms fail-open timeout, logs multi-axis decisions to `~/.local/state/clearance/decisions.jsonl`, and routes `/grill-me` clarification templates by `(type, lang)`.

## Hook Installation, Coexistence & Module Toggles

### Install or Migrate `~/.gemini/config/hooks.json`

Run the idempotent installer from the repository root:

```bash
./hook/install_hooks.sh
```

What `hook/install_hooks.sh` (wrapping `hook/install_hooks.py`) does:
- Upserts a single `"clearance"` entry in `~/.gemini/config/hooks.json` containing `"SessionStart"` (`hook/staged_plan_hook.py`) and `"PreInvocation"` (`hook/clearance_hook.py`) using absolute paths.
- Removes any legacy `"staged-plan-workflow"` entry so `SessionStart` never double-fires, while preserving unrelated user hooks and writing a `.bak` backup on modification.
- Prints a notice if a legacy `~/.gemini/config/hooks/staged-plan.py` file still exists on disk for optional manual removal.

Supported flags:
- `--hooks-json PATH`: target an alternate `hooks.json` path (default: `~/.gemini/config/hooks.json`)
- `--without-staged-plan`: omit/remove the `SessionStart` staged-plan hook from `"clearance"`
- `--without-grill`: omit/remove the `PreInvocation` `/grill-me` hook from `"clearance"`
- `--uninstall`: remove the `"clearance"` entry from `hooks.json` while leaving other hooks untouched
- `--dry-run`: preview the resulting JSON and actions without modifying disk

### Coexistence Rules

- **No active `plan.md`:** If a prompt is vague, `PreInvocation` (`/grill-me`) clarifies requirements first, and `SessionStart` (`staged-plan`) instructs the agent to save a phased `plan.md` before editing code.
- **Active `plan.md`:** When `lastUserInput` looks like a plan/phase continuation (English or PT-BR, e.g., `"continue"`, `"next phase"`, `"implement phase 2"`, `"faz a próxima fase"`, `"continua o plano"`), `clearance_hook.py` skips `/grill-me` without querying the daemon; unrelated vague prompts and prompts in completed plans still route through the daemon normally.

### Module Toggles

Both hook modules fail open with `{}` when disabled via environment variables (falsy values: `0`, `false`, `no`, `off`):
- `CLEARANCE_STAGED_PLAN=0` — disable `hook/staged_plan_hook.py`
- `CLEARANCE_GRILL=0` — disable `hook/clearance_hook.py`
- `CLEARANCE_DISABLE_MODULES=staged_plan,grill` — comma-separated list of disabled modules (`staged_plan`, `grill`)

## Daemon Unix-Socket Contract

Send one newline-terminated JSON object to `$XDG_RUNTIME_DIR/clearance.sock`:

```json
{"text": "analisa essa matrícula anexa e vê se tem algum problema"}
```

Response:

```json
{
  "prob": 0.8742,
  "trigger": true,
  "threshold": 0.8,
  "lang": "por",
  "lang_prob": 0.9961,
  "type": "legal",
  "type_prob": 0.9184,
  "latency_ms": 15.2
}
```

On malformed input or oversized requests (`> 65536` bytes), the daemon returns `{"error": "..."}`. For legacy 3-artifact bundles without `lang_head.json`/`type_head.json`, `lang`, `lang_prob`, `type`, and `type_prob` are `null`.

## Exported Model Bundle (5 Artifacts)

Located in `~/.local/share/clearance/model/` (overridable via `CLEARANCE_MODEL_DIR`):

- `model_quantized.onnx` — INT8-quantized `multilingual-e5-small` backbone
- `tokenizer.json` — Hugging Face fast tokenizer config
- `head.json` — Logistic head weights, `prefix`, `pooling`, `max_length`, `threshold`, and `thresholds_by_type`
- `lang_head.json` — Pure-NumPy TF-IDF (`char_wb` 2–4) + `LogisticRegression` weights for `eng`/`por`
- `type_head.json` — Pure-NumPy TF-IDF (`FeatureUnion` of `word` 1–2 and `char_wb` 3–5) + `LogisticRegression` weights for `code`/`doc`/`legal`

## Active-Learning & Retrain Loop

### 1. Review Logged Decisions

Inspect recent hook scores in `~/.local/state/clearance/decisions.jsonl`:

```bash
tail -n 30 ~/.local/state/clearance/decisions.jsonl
```

Each line records:
- `ts`: UTC ISO-8601 timestamp
- `conversation_id`: Conversation identifier
- `prompt`: User prompt text
- `prob`: Predicted probability of being underspecified (`label: 1`)
- `threshold`: Active threshold applied for the predicted `type`
- `triggered`: Whether a `/grill-me` system message was injected
- `lang`, `lang_prob`: Predicted language (`eng` / `por`) and confidence
- `type`, `type_prob`: Predicted domain (`code` / `doc` / `legal`) and confidence

### 2. Append Corrected Examples & Maintain Fixed Splits

Add misclassified or borderline prompts to `/home/leocura/Projects/clearance/prompts.jsonl`, one JSON object per line with the multi-axis schema:

- `text`: non-empty prompt string
- `label`: `1` (vague / underspecified) or `0` (clear / actionable)
- `lang`: `"eng"` or `"por"`
- `type`: `"code"`, `"doc"`, or `"legal"`

Example:

```json
{"text": "build a billing dashboard", "label": 1, "lang": "eng", "type": "code"}
{"text": "lista todos os ônus reais ativos nessa matrícula em tabela markdown", "label": 0, "lang": "por", "type": "doc"}
```

When regenerating fixed stratified splits (`train.jsonl` ~80% and `eval.jsonl` ~20%, grouping near-duplicates together), run:

```bash
.venv-train/bin/python scripts/split_dataset.py --input prompts.jsonl --train-out train.jsonl --eval-out eval.jsonl
```

### 3. Retrain, Verify Parity, Swap & Restart

Run the single retrain script from the repository root:

```bash
cd /home/leocura/Projects/clearance
./scripts/retrain.sh
```

What `scripts/retrain.sh` does:
1. **Validates `prompts.jsonl`**: checks line-by-line JSON, multi-axis schema (`text`, `label`, `lang`, `type`), minimum dataset size (`>= 20`), minimum per-class count (`>= 5`), class balance (`>= 20%` minority ratio), and coverage of all `lang` and `type` classes.
2. **Trains** the `lang`, `type`, and `vague` models via `.venv-train/bin/python trainer/train.py`, automatically using the fixed `train.jsonl` + `eval.jsonl` split when aligned with `prompts.jsonl`.
3. **Exports & verifies parity** into a temporary staging directory via `.venv-train/bin/python trainer/export.py` (aborts before touching the live model if FP32/INT8 `vague` parity or NumPy-vs-sklearn `lang`/`type` parity fails).
4. **Atomically swaps** the 5-artifact bundle (`model_quantized.onnx`, `tokenizer.json`, `head.json`, `lang_head.json`, `type_head.json`) into `~/.local/share/clearance/model/`.
5. **Restarts `clearance.service`**, runs a 4-quadrant Unix-socket smoke test (`eng/code`, `por/code`, `por/doc`, `por/legal`), and saves minimodel card metadata to `trainer/.build/model_card.json`.

Optional flags:
- `--prompts PATH`: use an alternate JSONL dataset path
- `--eval PATH`: use an alternate fixed holdout JSONL path (defaults to `eval.jsonl` when present)
- `--model-dir PATH`: use an alternate live model directory
- `--threshold FLOAT`: override the decision threshold in `head.json`
- `--skip-restart`: skip `systemctl --user restart clearance.service` and the socket smoke test

## Running Tests

```bash
.venv-runtime/bin/python -m unittest discover -s tests -v
```
