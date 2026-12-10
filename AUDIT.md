# Clearance Codebase Audit

**Scope:** Full-project static review and non-destructive environment/schema checks across `daemon/`, `hook/`, `trainer/`, `scripts/`, `prompts.jsonl`, and project root artifacts.  
**Date:** 2026-12-10

---

## Executive Summary

The overall architecture—isolating offline SetFit training (`.venv-train`) from a slim INT8 ONNX Unix-socket daemon (`.venv-runtime`) and a stdlib-only `agy` `PreInvocation` hook—is clean and well-aligned with the latency and dependency goals. Static compilation (`py_compile`), runtime imports (`onnxruntime`, `tokenizers`, `numpy`), and `prompts.jsonl` validation (120 balanced ASCII records, 0 duplicates) all pass.

However, the audit identified **14 concrete issues** across correctness, concurrency, ML evaluation methodology, deployment atomicity, and repository hygiene. The most impactful are:
1. **Single-client blocking in `daemon/server.py`**, where one slow or persistent client stalls the entire daemon beyond the hook's 500 ms fail-open timeout.
2. **Non-transactional model writes in `trainer/export.py` and `scripts/retrain.sh`**, which can leave the live model directory in a mixed or broken state on failure.
3. **253+ MiB of orphaned ONNX/quantization temp files** left in the repository root.
4. **Threshold-sweep saturation on a 24-sample eval split**, where all thresholds from `0.50` to `0.90` produce identical metrics.

---

## Findings by Severity

### High

#### 1. Single-threaded `accept()` loop blocks all clients on one slow/idle connection
- **Location:** `daemon/server.py` (`handle_connection` L121–145, `serve` L173–185)
- **Issue:** `serve()` accepts a connection and synchronously runs `handle_connection()` until EOF. `handle_connection()` uses `conn.settimeout(2.0)` and loops `for raw_line in reader:`. If a client connects and keeps the socket open without closing (or stalls mid-line), the entire daemon blocks for up to 2.0 s per read—exceeding `clearance_hook.py`'s `0.5 s` timeout and causing concurrent `agy` invocations to fail open.
- **Recommendation:** Handle each accepted socket in a short-lived worker thread (e.g., `concurrent.futures.ThreadPoolExecutor(max_workers=4)`), or switch to `selectors`/`asyncio` and enforce a per-request deadline (e.g., `0.5 s`) and single-request-per-connection if persistent connections aren't needed.

#### 2. `export.py` overwrites live `out_dir` artifacts before `verify_parity()` runs
- **Location:** `trainer/export.py` (`main` L266–325)
- **Issue:** `--out-dir` defaults to `~/.local/share/clearance/model`. `main()` writes `tokenizer.json`, `head.json`, and `model_quantized.onnx` directly into `out_dir` *before* calling `verify_parity()` (L318). If `export.py` is run directly (outside `retrain.sh`) and parity fails, the live model directory is already overwritten with unverified/broken artifacts.
- **Recommendation:** Export into a temporary staging directory first, run `verify_parity()` against the staged files, and only write/move into `out_dir` after parity passes.

#### 3. Non-atomic 3-file swap in `scripts/retrain.sh`
- **Location:** `scripts/retrain.sh` (L166–175)
- **Issue:** `retrain.sh` moves `model_quantized.onnx`, `tokenizer.json`, and `head.json` into `${MODEL_DIR}` one file at a time inside a `for` loop. If `mv` fails mid-loop or the daemon restarts during the loop, `${MODEL_DIR}` is left with a mismatched model/tokenizer/head bundle.
- **Recommendation:** Stage into `${MODEL_DIR}.new` (or a sibling directory), and perform a directory-level swap (e.g., `mv "${MODEL_DIR}" "${MODEL_DIR}.prev" && mv "${STAGING_DIR}" "${MODEL_DIR}"`, removing `.prev` on success and rolling back on failure).

---

### Medium

#### 4. `trainer/export.py` INT8 parity bound (`2e-2`) contradicts `plan.md` / `README.md` (`1e-3`)
- **Location:** `trainer/export.py` (L229–252, L272–273), `plan.md` (L77), `trainer/.build/model_card.json` (L27–31)
- **Issue:** `plan.md` specifies `max(abs(onnx_prob - pytorch_setfit_prob)) < 1e-3`. In `export.py`, `--max-diff 1e-3` is only enforced on **FP32** ONNX (`fp32_max_abs_diff = 2.0e-7`), while **INT8** ONNX uses `--max-quant-diff 2e-2` (actual `int8_max_abs_diff = 9.13e-3`, nearly 10× higher than `1e-3`).
- **Recommendation:** Keep `2e-2` (or `1e-2` + `threshold_flips == 0`) for INT8 dynamic quantization, as `1e-3` is unrealistic for INT8, and update `plan.md` and `README.md` to document the two distinct parity gates (`FP32 < 1e-3`, `INT8 < 2e-2` with `0` flips).

#### 5. Threshold sweep has zero discriminating power on 24 eval samples + data-leakage risk
- **Location:** `trainer/train.py` (`sweep_thresholds` L48–74, L86–92), `trainer/.build/train_metrics.json` (L7–71)
- **Issue:** On the 24-sample eval split, every threshold from `0.50` to `0.90` yields identical metrics (`precision=1.0`, `recall=0.833`, `f1=0.909`, `positives=10`), so `chosen_threshold = 0.8` is selected purely by tie-breaker. Additionally, as active-learning examples are appended to `prompts.jsonl` and `retrain.sh` re-runs with `random_state=42`, the 80/20 split shifts without deduplication or a locked holdout set, risking train/eval leakage if near-duplicates are added.
- **Recommendation:** Deduplicate `prompts.jsonl` before splitting (or group-split normalized text), and maintain a separate locked holdout set (or k-fold cross-validation on the training set) for threshold calibration as the dataset grows.

#### 6. Unbounded prompt tokenization & line buffering in `daemon/server.py`
- **Location:** `daemon/server.py` (`ClearanceModel.predict` L89, `handle_connection` L125–126)
- **Issue:** `handle_connection` reads arbitrarily long lines via `for raw_line in reader:`, and `self.tokenizer.encode(...)` tokenizes the entire string in Rust before `enable_truncation(max_length=512)` slices the result. A multi-megabyte prompt (e.g., pasted logs/dumps that slip past Stage 1) will spike memory and CPU latency.
- **Recommendation:** Cap request line size (e.g., 64 KiB) and/or slice `text` to a safe character ceiling (e.g., `text[:8192]`) before calling `tokenizer.encode()`.

#### 7. `hook/clearance_hook.py` marks conversation seen before daemon query & leaks `makefile` wrapper
- **Location:** `hook/clearance_hook.py` (`run_hook` L196–200, `query_daemon` L128–129)
- **Issue:**
  1. `mark_conversation_seen(conversation_id)` runs *before* `query_daemon()`. If the daemon is restarting or times out (`result is None`), the conversation is permanently marked seen even though no inference ran.
  2. `reader = sock.makefile(...)` is not wrapped in a `with` block (`with sock.makefile(...) as reader:`). In CPython, `socket.makefile()` increments `_io_refs` on the socket, keeping the underlying file descriptor open until `reader` is garbage-collected (harmless in one-shot CLI execution, but leaks FDs if `run_hook` is called in-process or in tests). Same pattern exists in `daemon/server.py` (L125).
- **Recommendation:** Move `mark_conversation_seen(conversation_id)` to after `query_daemon()` returns a non-`None` result, and use `with sock.makefile(...) as reader:` in both `clearance_hook.py` and `daemon/server.py`.

#### 8. `Stage 1` path regex misses quoted/parenthesized/punctuated paths
- **Location:** `hook/clearance_hook.py` (`STAGE1_PATH_RE` L37–39)
- **Issue:** `STAGE1_PATH_RE` requires `(?:^|\s)` before and `(?:\s|$|:)` after the path. Prompts like `fix "src/app.py"`, `check (daemon/server.py)`, or `update trainer/train.py.` fail to match Stage 1 and fall through to Stage 2 inference.
- **Recommendation:** Broaden boundary anchors to allow common delimiters/punctuation (e.g., quotes, backticks, parentheses, trailing `,`, `.`, `;`).

#### 9. `scripts/retrain.sh` smoke test crashes if `XDG_RUNTIME_DIR` is unset & parses logs with brittle regexes
- **Location:** `scripts/retrain.sh` (L32–60, L194, L243–249)
- **Issue:**
  1. The smoke test reads `os.environ["XDG_RUNTIME_DIR"]` directly without the `/run/user/{os.getuid()}` fallback used by `daemon/server.py` and `hook/clearance_hook.py`.
  2. `model_card.json` parity metrics are scraped from `export.py` stdout via regexes (`FP32 ONNX parity ...`), so any log format change silently sets parity fields to `null`.
  3. CLI flag parsing (`--prompts`, `--model-dir`, `--threshold`) accesses `$2` without checking `$# -ge 2`, producing a raw `set -u` unbound-variable error instead of a usage message.
- **Recommendation:** Use `os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"` in the smoke test, have `export.py` write a structured `export_metrics.json` file, and guard `$2` in the `case` statement.

---

### Low / Technical Debt

#### 10. Orphaned 253.6 MiB temporary ONNX/quantization files in repository root
- **Location:** `/home/leocura/Projects/clearance/`
  - `e10e6862-f48a-11f1-b775-698ba1097dd8.data` (132,848,640 bytes, mode `0600`)
  - `f646da34-f48a-11f1-a69c-8b0c3e75a3d1.data` (132,848,640 bytes, mode `0600`)
  - `sym_shape_infer_temp.onnx` (257,488 bytes)
- **Issue:** Leftover intermediate files from `onnxruntime.quantization` / symbolic shape inference running with CWD at the repo root.
- **Recommendation:** Delete these three files, run `quantize_dynamic` with `cwd` inside the `TemporaryDirectory` (or pass `use_external_data_format=False`), and add a `.gitignore` covering `*.onnx`, `*.data`, `.venv-*/`, `trainer/.build/`, and `__pycache__/`.

#### 11. Duplicated logic across `trainer/export.py`, `daemon/server.py`, and `hook/clearance_hook.py`
- **Location:** `apply_pooling()` (`trainer/export.py` L48–66 & `daemon/server.py` L22–40), `sigmoid()` (`trainer/export.py` L69–71 & `daemon/server.py` L43–48), `default_socket_path()` / `get_socket_path()` (`daemon/server.py` L113–118 & `hook/clearance_hook.py` L77–82).
- **Issue:** Bug fixes or new pooling modes must be manually synced across files.
- **Recommendation:** Acceptable for `clearance_hook.py` (must remain zero-dependency standalone stdlib), but `trainer/export.py` and `daemon/server.py` can share a tiny stdlib/numpy helper module or be kept explicitly tested for parity.

#### 12. Schema validation gaps in `trainer/train.py` vs `scripts/retrain.sh`
- **Location:** `trainer/train.py` (`load_prompts` L31, L124) vs `scripts/retrain.sh` (L98–101)
- **Issue:**
  1. `train.py` uses `label not in (0, 1)`, which accepts booleans (`True`/`False`), and allows empty/whitespace-only `text`.
  2. `train.py` L124 hardcodes `[:, 1]` on `predict_proba()` instead of indexing `list(model.model_head.classes_).index(1)` as `export.py` does.
  3. `export.py` L297–298 assumes `classes_ == [0, 1]` when extracting `coef_[0]` and `intercept_[0]`; if `classes_` were ever `[1, 0]`, `verify_parity` would fail or flip signs.
- **Recommendation:** Align `train.py`'s `load_prompts` with `retrain.sh`'s stricter checks, index `classes_.index(1)` in `train.py`, and assert `classes == [0, 1]` in `export.py`.

#### 13. Unbounded state files & plaintext prompt logging
- **Location:** `hook/clearance_hook.py` (`log_decision` L152–166, `mark_conversation_seen` L106–114)
- **Issue:** `~/.local/state/clearance/decisions.jsonl` grows without bound and stores full user prompts in plaintext; `clearance-seen/` marker files are never pruned.
- **Recommendation:** Add simple log rotation (e.g., truncate/rotate above 5–10 MiB) and consider pruning `clearance-seen/` markers older than 7 days if `/tmp` is used.

#### 14. Missing git repository, `.gitignore`, and automated tests
- **Location:** Project root, `daemon/clearance.service`
- **Issue:** No `.git` repository or `.gitignore` exists; no unit/integration tests cover `clearance_hook.py` Stage 1 regexes, fail-open behavior, or `daemon/server.py` protocol handling; `plan.md` still has unchecked `- [ ]` items for completed Phases 1–4.
- **Recommendation:** Initialize git with `.gitignore`, add a lightweight `pytest` / `unittest` suite for `hook/` and `daemon/`, and archive or update `plan.md`.

---

## Non-Destructive Checks Performed

| Check | Result |
| --- | --- |
| `py_compile` (`trainer/train.py`, `trainer/export.py`, `daemon/server.py`, `hook/clearance_hook.py`) | Passed |
| `.venv-runtime` imports (`onnxruntime`, `tokenizers`, `numpy`) | Passed |
| `prompts.jsonl` schema & balance check | 120 lines, `{1: 60, 0: 60}`, 0 duplicates, 0 non-ASCII |
| `~/.local/share/clearance/model` & `systemctl --user status` | Not accessible from sandbox (expected) |
