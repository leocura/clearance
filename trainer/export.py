#!/usr/bin/env python3
"""Export the multi-axis clearance bundle (ONNX INT8 + tokenizer + 3 linear heads)
and verify numerical parity against PyTorch SetFit and scikit-learn on eval.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from setfit import SetFitModel
from tokenizers import Tokenizer

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from clearance_common import TfidfLinearHead, apply_pooling  # noqa: E402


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


def load_eval_records(eval_path: Path) -> list[dict[str, object]]:
    """Load records from eval JSONL file."""
    records: list[dict[str, object]] = []
    with eval_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    if not records:
        raise ValueError(f"No evaluation records found in {eval_path}")
    return records


def resolve_train_config(
    metrics_path: Path | None,
    threshold_override: float | None,
    prefix_override: str | None,
) -> dict[str, object]:
    """Resolve threshold, thresholds_by_type, backbone, prefix, and lexical metrics from train_metrics.json."""
    backbone = "intfloat/multilingual-e5-small"
    threshold = 0.80
    thresholds_by_type: dict[str, float] = {}
    prefix: str | None = None
    lexical_metrics: dict[str, object] = {}

    if metrics_path is not None and metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        backbone = str(metrics.get("backbone", backbone))
        if "chosen_threshold" in metrics:
            threshold = float(metrics["chosen_threshold"])
        raw_tbt = metrics.get("thresholds_by_type")
        if isinstance(raw_tbt, dict):
            thresholds_by_type = {str(k): float(v) for k, v in raw_tbt.items()}
        if "prefix" in metrics:
            prefix = str(metrics["prefix"])
        if isinstance(metrics.get("lexical"), dict):
            lexical_metrics = metrics["lexical"]

    if threshold_override is not None:
        threshold = float(threshold_override)

    if prefix_override is not None:
        prefix = prefix_override
    elif prefix is None:
        prefix = "query: " if "e5" in backbone.lower() else ""

    return {
        "threshold": threshold,
        "thresholds_by_type": thresholds_by_type,
        "backbone": backbone,
        "prefix": prefix,
        "lexical": lexical_metrics,
    }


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

    fp32_proto = onnx.load(str(fp32_onnx_path))
    # FFN intermediate/output dense layers in XLM-R exhibit activation outliers under INT8 PTQ;
    # keeping those 24 nodes in FP32 while quantizing Gather + attention preserves <2e-2 parity.
    ffn_nodes = [
        n.name
        for n in fp32_proto.graph.node
        if n.op_type in ("MatMul", "Gemm")
        and ("intermediate/dense" in n.name or ("output/dense" in n.name and "attention" not in n.name))
    ]

    prev_cwd = Path.cwd()
    try:
        os.chdir(fp32_onnx_path.parent)
        quantize_dynamic(
            model_input=str(fp32_onnx_path),
            model_output=str(out_onnx_path),
            weight_type=QuantType.QInt8,
            per_channel=True,
            reduce_range=True,
            nodes_to_exclude=ffn_nodes,
            extra_options={"MatMulConstBOnly": True},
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
    eval_records: list[dict[str, object]],
    max_fp32_diff: float,
    max_int8_diff: float,
) -> dict[str, float | int]:
    """Verify FP32 and INT8 ONNX + tokenizers + numpy parity against PyTorch SetFit."""
    texts = [str(r["text"]) for r in eval_records]
    head = json.loads((out_dir / "head.json").read_text(encoding="utf-8"))
    prefix = str(head.get("prefix", ""))
    prefixed_texts = [f"{prefix}{t}" for t in texts] if prefix else texts

    classes = list(setfit_model.model_head.classes_)
    pos_label = int(head["positive_label"])
    pos_idx = classes.index(pos_label)
    pt_probs = np.asarray(setfit_model.predict_proba(prefixed_texts), dtype=np.float64)[:, pos_idx]

    tokenizer = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    max_length = int(head.get("max_length", 512))
    tokenizer.enable_truncation(max_length=max_length)

    fp32_probs = score_onnx_model(fp32_onnx_path, tokenizer, head, texts)
    fp32_diffs = np.abs(fp32_probs - pt_probs)
    fp32_max = float(np.max(fp32_diffs))
    fp32_mean = float(np.mean(fp32_diffs))
    print(
        f"FP32 ONNX parity ({len(texts)} prompts, prefix={prefix!r}): "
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

    thresholds_by_type = head.get("thresholds_by_type") or {}
    type_flips = 0
    if thresholds_by_type and all("type" in r for r in eval_records):
        active_thresh = np.asarray(
            [float(thresholds_by_type.get(str(r["type"]), threshold)) for r in eval_records],
            dtype=np.float64,
        )
        type_flips = int(np.sum((int8_probs >= active_thresh) != (pt_probs >= active_thresh)))

    print(
        f"INT8 ONNX parity ({len(texts)} prompts): "
        f"max_abs_diff={int8_max:.6e}, mean_abs_diff={int8_mean:.6e}, "
        f"threshold_flips={flips} (at {threshold:.2f}), type_threshold_flips={type_flips}"
    )
    if int8_max >= max_int8_diff:
        raise AssertionError(
            f"INT8 parity check failed: max_abs_diff={int8_max:.6e} >= {max_int8_diff:.6e}"
        )
    if flips > 0 or type_flips > 0:
        raise AssertionError(
            f"INT8 parity check failed: {flips} global flips / {type_flips} per-type flips"
        )

    return {
        "eval_count": len(texts),
        "fp32_max_abs_diff": fp32_max,
        "fp32_mean_abs_diff": fp32_mean,
        "int8_max_abs_diff": int8_max,
        "int8_mean_abs_diff": int8_mean,
        "int8_threshold_flips": flips,
        "int8_type_threshold_flips": type_flips,
    }


def verify_lexical_parity(
    axis: str,
    pipeline_path: Path,
    head_path: Path,
    texts: list[str],
    max_diff: float = 1e-6,
) -> dict[str, float | int]:
    """Verify pure-NumPy TfidfLinearHead parity against scikit-learn Pipeline."""
    with pipeline_path.open("rb") as pf:
        sk_pipeline = pickle.load(pf)
    np_head = TfidfLinearHead.from_file(head_path)

    sk_classes = [str(c) for c in sk_pipeline.named_steps["clf"].classes_.tolist()]
    if sk_classes != np_head.classes:
        raise AssertionError(
            f"{axis} class order mismatch: sklearn={sk_classes} vs json={np_head.classes}"
        )

    sk_probs = np.asarray(sk_pipeline.predict_proba(texts), dtype=np.float64)
    np_probs = np.vstack([np_head.predict_proba(t) for t in texts])

    max_abs_diff = float(np.max(np.abs(np_probs - sk_probs)))
    mean_abs_diff = float(np.mean(np.abs(np_probs - sk_probs)))
    class_mismatches = int(np.sum(np.argmax(np_probs, axis=1) != np.argmax(sk_probs, axis=1)))
    print(
        f"Lexical [{axis}] NumPy vs sklearn parity ({len(texts)} prompts): "
        f"max_abs_diff={max_abs_diff:.6e}, mean_abs_diff={mean_abs_diff:.6e}, "
        f"class_mismatches={class_mismatches}"
    )
    if max_abs_diff >= max_diff:
        raise AssertionError(
            f"{axis} lexical parity check failed: max_abs_diff={max_abs_diff:.6e} >= {max_diff:.6e}"
        )
    if class_mismatches > 0:
        raise AssertionError(
            f"{axis} lexical parity check failed: {class_mismatches} class mismatches"
        )
    return {
        "eval_count": len(texts),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "class_mismatches": class_mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export multi-axis clearance bundle to INT8 ONNX + heads.")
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
        help="Path to write structured parity metrics JSON (defaults to <model-dir>/../export_metrics.json).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / ".local" / "share" / "clearance" / "model",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--prefix", type=str, default=None)
    parser.add_argument("--max-diff", type=float, default=1e-3)
    parser.add_argument("--max-quant-diff", type=float, default=2e-2)
    parser.add_argument("--max-lexical-diff", type=float, default=1e-6)
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser()
    build_dir = args.model_dir.parent
    eval_records = load_eval_records(args.eval_path)
    eval_texts = [str(r["text"]) for r in eval_records]

    setfit_model = SetFitModel.from_pretrained(str(args.model_dir))
    pooling_mode = detect_pooling_mode(setfit_model)
    cfg = resolve_train_config(args.metrics_path, args.threshold, args.prefix)
    threshold = float(cfg["threshold"])  # type: ignore[arg-type]
    thresholds_by_type: dict[str, float] = cfg["thresholds_by_type"]  # type: ignore[assignment]
    backbone = str(cfg["backbone"])
    prefix = str(cfg["prefix"])

    classes = list(setfit_model.model_head.classes_)
    pos_label = 1
    if classes != [0, 1]:
        raise ValueError(f"Expected binary classes [0, 1], got {classes}")

    head_data = {
        "coef": [float(x) for x in setfit_model.model_head.coef_[0].tolist()],
        "intercept": float(setfit_model.model_head.intercept_[0]),
        "threshold": threshold,
        "thresholds_by_type": thresholds_by_type,
        "prefix": prefix,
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
        lang_head_staged = staging_dir / "lang_head.json"
        type_head_staged = staging_dir / "type_head.json"

        tokenizer_src = args.model_dir / "tokenizer.json"
        if tokenizer_src.exists():
            shutil.copy2(tokenizer_src, tokenizer_staged)
        else:
            setfit_model.model_body.tokenizer.backend_tokenizer.save(str(tokenizer_staged))

        head_staged.write_text(json.dumps(head_data, indent=2) + "\n", encoding="utf-8")
        export_onnx_int8(setfit_model, onnx_staged, fp32_onnx_path)

        vague_parity = verify_parity(
            setfit_model,
            staging_dir,
            fp32_onnx_path,
            eval_records,
            args.max_diff,
            args.max_quant_diff,
        )

        lexical_parity: dict[str, dict[str, float | int]] = {}
        for axis, staged_path in (("lang", lang_head_staged), ("type", type_head_staged)):
            src_head = build_dir / f"{axis}_head.json"
            src_pkl = build_dir / f"{axis}_pipeline.pkl"
            if not src_head.exists() or not src_pkl.exists():
                raise FileNotFoundError(
                    f"Missing lexical training artifact for {axis!r} in {build_dir} "
                    f"(expected {src_head.name} and {src_pkl.name})"
                )
            shutil.copy2(src_head, staged_path)
            lexical_parity[axis] = verify_lexical_parity(
                axis, src_pkl, staged_path, eval_texts, max_diff=args.max_lexical_diff
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts = (
            onnx_staged,
            tokenizer_staged,
            head_staged,
            lang_head_staged,
            type_head_staged,
        )
        for artifact in artifacts:
            shutil.copy2(artifact, out_dir / artifact.name)

    export_metrics_path = args.export_metrics_path or (build_dir / "export_metrics.json")
    export_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    export_metrics = {
        **vague_parity,
        "vague": vague_parity,
        "lang": {
            "parity": lexical_parity["lang"],
            "eval": (cfg["lexical"] or {}).get("lang", {}),  # type: ignore[union-attr]
        },
        "type": {
            "parity": lexical_parity["type"],
            "eval": (cfg["lexical"] or {}).get("type", {}),  # type: ignore[union-attr]
        },
    }
    export_metrics_path.write_text(
        json.dumps(export_metrics, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nExported 5-artifact bundle to {out_dir}:")
    print(
        f"  - model_quantized.onnx "
        f"({(out_dir / 'model_quantized.onnx').stat().st_size / (1024 * 1024):.2f} MiB)"
    )
    print("  - tokenizer.json")
    print(
        f"  - head.json (pooling={pooling_mode}, prefix={prefix!r}, "
        f"threshold={threshold:.2f}, thresholds_by_type={thresholds_by_type})"
    )
    print(f"  - lang_head.json ({(out_dir / 'lang_head.json').stat().st_size / 1024:.1f} KiB)")
    print(f"  - type_head.json ({(out_dir / 'type_head.json').stat().st_size / 1024:.1f} KiB)")
    print(f"Saved export metrics to {export_metrics_path}")


if __name__ == "__main__":
    main()
