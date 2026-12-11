#!/usr/bin/env python3
"""Export the trained SetFit model to quantized INT8 ONNX + tokenizer.json + head.json
and verify numerical parity against PyTorch SetFit on the held-out eval split.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from setfit import SetFitModel
from tokenizers import Tokenizer

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from clearance_common import apply_pooling  # noqa: E402


def detect_pooling_mode(setfit_model: SetFitModel) -> str:
    """Inspect SentenceTransformer modules to determine exact pooling + normalization."""
    pooling_kind = None
    has_normalize = False

    for module in setfit_model.model_body:
        cls_name = type(module).__name__
        if cls_name == "Pooling":
            mode = getattr(module, "pooling_mode", None)
            if mode == "cls" or getattr(module, "pooling_mode_cls_token", False):
                pooling_kind = "cls"
            elif mode == "mean" or getattr(module, "pooling_mode_mean_tokens", False):
                pooling_kind = "mean"
            else:
                raise ValueError(f"Unsupported SentenceTransformer pooling mode: {mode!r}")
        elif cls_name == "Normalize":
            has_normalize = True

    if pooling_kind is None:
        raise ValueError("Could not find Pooling module in SetFit model_body")

    if has_normalize or getattr(setfit_model, "normalize_embeddings", False):
        return f"{pooling_kind}_norm"
    return pooling_kind


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def load_eval_texts(eval_path: Path) -> list[str]:
    """Load texts from eval JSONL file."""
    texts: list[str] = []
    with eval_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            texts.append(json.loads(line)["text"])
    if not texts:
        raise ValueError(f"No evaluation records found in {eval_path}")
    return texts


def resolve_threshold_and_backbone(
    metrics_path: Path | None, threshold_override: float | None
) -> tuple[float, str]:
    """Resolve decision threshold and backbone name from train_metrics.json."""
    backbone = "BAAI/bge-small-en-v1.5"
    threshold = 0.80

    if metrics_path is not None and metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        backbone = str(metrics.get("backbone", backbone))
        if "chosen_threshold" in metrics:
            threshold = float(metrics["chosen_threshold"])

    if threshold_override is not None:
        threshold = float(threshold_override)

    return threshold, backbone


def export_onnx_int8(
    setfit_model: SetFitModel, out_onnx_path: Path, fp32_onnx_path: Path
) -> None:
    """Export the transformer backbone to FP32 ONNX and quantize dynamically to INT8."""
    transformer_module = setfit_model.model_body[0]
    auto_model = transformer_module.auto_model
    auto_model.cpu().eval()

    tokenizer = setfit_model.model_body.tokenizer
    sample = tokenizer(
        "build an admin dashboard",
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    input_ids = sample["input_ids"]
    attention_mask = sample["attention_mask"]

    class EncoderWrapper(torch.nn.Module):
        def __init__(self, encoder: torch.nn.Module) -> None:
            super().__init__()
            self.encoder = encoder

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor
        ) -> torch.Tensor:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            return outputs.last_hidden_state

    wrapper = EncoderWrapper(auto_model).eval()

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask),
            str(fp32_onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
            },
            opset_version=14,
            do_constant_folding=True,
            dynamo=False,
        )

    prev_cwd = Path.cwd()
    try:
        os.chdir(fp32_onnx_path.parent)
        quantize_dynamic(
            model_input=str(fp32_onnx_path),
            model_output=str(out_onnx_path),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            reduce_range=True,
            use_external_data_format=False,
        )
    finally:
        os.chdir(prev_cwd)


def score_onnx_model(
    onnx_path: Path,
    tokenizer: Tokenizer,
    head: dict[str, object],
    texts: list[str],
) -> np.ndarray:
    """Run ONNX + numpy pooling + logistic regression head across texts."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    coef = np.asarray(head["coef"], dtype=np.float64)
    intercept = float(head["intercept"])  # type: ignore[arg-type]
    prefix = str(head.get("prefix", ""))
    pooling = str(head["pooling"])

    probs: list[float] = []
    for text in texts:
        enc = tokenizer.encode(f"{prefix}{text}")
        input_ids = np.asarray([enc.ids], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask], dtype=np.int64)
        (last_hidden,) = session.run(
            ["last_hidden_state"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )
        emb = apply_pooling(last_hidden, attention_mask, pooling)[0].astype(np.float64)
        logit = float(np.dot(coef, emb) + intercept)
        probs.append(float(sigmoid(np.asarray(logit))))
    return np.asarray(probs, dtype=np.float64)


def verify_parity(
    setfit_model: SetFitModel,
    out_dir: Path,
    fp32_onnx_path: Path,
    eval_path: Path,
    max_fp32_diff: float,
    max_int8_diff: float,
) -> dict[str, float | int]:
    """Verify FP32 and INT8 ONNX + tokenizers + numpy parity against PyTorch SetFit."""
    texts = load_eval_texts(eval_path)
    head = json.loads((out_dir / "head.json").read_text(encoding="utf-8"))

    classes = list(setfit_model.model_head.classes_)
    pos_label = int(head["positive_label"])
    pos_idx = classes.index(pos_label)
    pt_probs = np.asarray(setfit_model.predict_proba(texts), dtype=np.float64)[:, pos_idx]

    tokenizer = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    max_length = int(head.get("max_length", 512))
    tokenizer.enable_truncation(max_length=max_length)

    fp32_probs = score_onnx_model(fp32_onnx_path, tokenizer, head, texts)
    fp32_diffs = np.abs(fp32_probs - pt_probs)
    fp32_max = float(np.max(fp32_diffs))
    fp32_mean = float(np.mean(fp32_diffs))
    print(
        f"FP32 ONNX parity ({len(texts)} prompts): "
        f"max_abs_diff={fp32_max:.6e}, mean_abs_diff={fp32_mean:.6e}"
    )
    if fp32_max >= max_fp32_diff:
        raise AssertionError(
            f"FP32 parity check failed: max_abs_diff={fp32_max:.6e} >= {max_fp32_diff:.6e}"
        )

    int8_probs = score_onnx_model(out_dir / "model_quantized.onnx", tokenizer, head, texts)
    int8_diffs = np.abs(int8_probs - pt_probs)
    int8_max = float(np.max(int8_diffs))
    int8_mean = float(np.mean(int8_diffs))
    threshold = float(head["threshold"])
    flips = int(np.sum((int8_probs >= threshold) != (pt_probs >= threshold)))
    print(
        f"INT8 ONNX parity ({len(texts)} prompts): "
        f"max_abs_diff={int8_max:.6e}, mean_abs_diff={int8_mean:.6e}, "
        f"threshold_flips={flips} (at {threshold:.2f})"
    )
    if int8_max >= max_int8_diff:
        raise AssertionError(
            f"INT8 parity check failed: max_abs_diff={int8_max:.6e} >= {max_int8_diff:.6e}"
        )
    if flips > 0:
        raise AssertionError(
            f"INT8 parity check failed: {flips} decision flips at threshold {threshold:.2f}"
        )

    return {
        "eval_count": len(texts),
        "fp32_max_abs_diff": fp32_max,
        "fp32_mean_abs_diff": fp32_mean,
        "int8_max_abs_diff": int8_max,
        "int8_mean_abs_diff": int8_mean,
        "int8_threshold_flips": flips,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SetFit model to INT8 ONNX bundle.")
    parser.add_argument(
        "--model-dir", type=Path, default=Path("trainer/.build/setfit-model")
    )
    parser.add_argument(
        "--eval-path", type=Path, default=Path("trainer/.build/eval.jsonl")
    )
    parser.add_argument(
        "--metrics-path", type=Path, default=Path("trainer/.build/train_metrics.json")
    )
    parser.add_argument(
        "--export-metrics-path",
        type=Path,
        default=None,
        help="Optional path to write structured parity metrics JSON.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / ".local" / "share" / "clearance" / "model",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--max-diff", type=float, default=1e-3)
    parser.add_argument("--max-quant-diff", type=float, default=2e-2)
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser()

    setfit_model = SetFitModel.from_pretrained(str(args.model_dir))
    pooling_mode = detect_pooling_mode(setfit_model)
    threshold, backbone = resolve_threshold_and_backbone(args.metrics_path, args.threshold)

    classes = list(setfit_model.model_head.classes_)
    pos_label = 1
    if classes != [0, 1]:
        raise ValueError(f"Expected binary classes [0, 1], got {classes}")

    head_data = {
        "coef": [float(x) for x in setfit_model.model_head.coef_[0].tolist()],
        "intercept": float(setfit_model.model_head.intercept_[0]),
        "threshold": threshold,
        "prefix": "",
        "pooling": pooling_mode,
        "backbone": backbone,
        "positive_label": pos_label,
        "max_length": int(setfit_model.model_body.max_seq_length),
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        staging_dir = tmp_path / "staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        fp32_onnx_path = tmp_path / "model_fp32.onnx"

        onnx_staged = staging_dir / "model_quantized.onnx"
        tokenizer_staged = staging_dir / "tokenizer.json"
        head_staged = staging_dir / "head.json"

        tokenizer_src = args.model_dir / "tokenizer.json"
        if tokenizer_src.exists():
            shutil.copy2(tokenizer_src, tokenizer_staged)
        else:
            setfit_model.model_body.tokenizer.backend_tokenizer.save(str(tokenizer_staged))

        head_staged.write_text(json.dumps(head_data, indent=2) + "\n", encoding="utf-8")
        export_onnx_int8(setfit_model, onnx_staged, fp32_onnx_path)

        parity_metrics = verify_parity(
            setfit_model,
            staging_dir,
            fp32_onnx_path,
            args.eval_path,
            args.max_diff,
            args.max_quant_diff,
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        for artifact in (onnx_staged, tokenizer_staged, head_staged):
            shutil.copy2(artifact, out_dir / artifact.name)

    if args.export_metrics_path is not None:
        args.export_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        args.export_metrics_path.write_text(
            json.dumps(parity_metrics, indent=2) + "\n", encoding="utf-8"
        )

    print(f"Exported bundle to {out_dir}:")
    print(
        f"  - model_quantized.onnx "
        f"({(out_dir / 'model_quantized.onnx').stat().st_size / (1024 * 1024):.2f} MiB)"
    )
    print("  - tokenizer.json")
    print(f"  - head.json (pooling={pooling_mode}, threshold={threshold:.2f})")


if __name__ == "__main__":
    main()
