#!/usr/bin/env python3
"""Train the SetFit vague-prompt detector baseline on an 80/20 stratified split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import Dataset
from setfit import SetFitModel, Trainer, TrainingArguments
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split


def load_prompts(path: Path) -> tuple[list[str], list[int]]:
    """Load, validate, and deduplicate JSONL prompt records."""
    texts: list[str] = []
    labels: list[int] = []
    seen: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_num}: expected JSON object")
            text = record.get("text")
            label = record.get("label")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Line {line_num}: 'text' must be a non-empty string")
            if isinstance(label, bool) or label not in (0, 1):
                raise ValueError(f"Line {line_num}: invalid label {label!r}")
            norm = " ".join(text.strip().split())
            if norm in seen:
                if seen[norm] != int(label):
                    raise ValueError(
                        f"Line {line_num}: conflicting labels for prompt {norm!r} "
                        f"({seen[norm]} vs {label})"
                    )
                continue
            seen[norm] = int(label)
            texts.append(text)
            labels.append(int(label))
    if not texts:
        raise ValueError(f"No records found in {path}")
    return texts, labels


def write_jsonl(path: Path, texts: list[str], labels: list[int]) -> None:
    """Write text/label pairs to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for text, label in zip(texts, labels, strict=True):
            f.write(json.dumps({"text": text, "label": label}, ensure_ascii=True) + "\n")


def sweep_thresholds(
    y_true: np.ndarray, probs: np.ndarray
) -> tuple[list[dict[str, float]], float]:
    """Sweep thresholds 0.50..0.90 and pick a precision-first default in [0.70, 0.80]."""
    thresholds = [round(0.50 + 0.05 * i, 2) for i in range(9)]
    rows: list[dict[str, float]] = []
    for thresh in thresholds:
        preds = (probs >= thresh).astype(int)
        precision = float(precision_score(y_true, preds, zero_division=0))
        recall = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        rows.append(
            {
                "threshold": thresh,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "positives": int(preds.sum()),
            }
        )

    candidates = [r for r in rows if 0.70 <= r["threshold"] <= 0.80]
    best = max(
        candidates,
        key=lambda r: (r["precision"], r["f1"], r["recall"], r["threshold"]),
    )
    return rows, float(best["threshold"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SetFit vague-prompt detector.")
    parser.add_argument("--prompts", type=Path, default=Path("prompts.jsonl"))
    parser.add_argument(
        "--eval-prompts",
        type=Path,
        default=None,
        help="Optional fixed holdout JSONL; if omitted, uses an 80/20 stratified split.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        help="Optional StratifiedKFold CV folds (>=2) for out-of-fold threshold calibration.",
    )
    parser.add_argument(
        "--train-full",
        action="store_true",
        help="After threshold calibration, retrain final model on 100%% of training data.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("trainer/.build"))
    parser.add_argument("--model-name", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    texts, labels = load_prompts(args.prompts)
    if args.eval_prompts is not None:
        eval_texts, eval_labels = load_prompts(args.eval_prompts)
        eval_norms = {" ".join(t.strip().split()) for t in eval_texts}
        filtered = [
            (t, l)
            for t, l in zip(texts, labels, strict=True)
            if " ".join(t.strip().split()) not in eval_norms
        ]
        train_texts = [t for t, _ in filtered]
        train_labels = [l for _, l in filtered]
    else:
        train_texts, eval_texts, train_labels, eval_labels = train_test_split(
            texts,
            labels,
            test_size=0.2,
            stratify=labels,
            random_state=args.seed,
        )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = out_dir / "eval.jsonl"
    write_jsonl(eval_path, eval_texts, eval_labels)
    print(
        f"Loaded {len(texts)} prompts -> train={len(train_texts)} "
        f"(pos={sum(train_labels)}), eval={len(eval_texts)} (pos={sum(eval_labels)})"
    )
    print(f"Saved eval split to {eval_path}")

    def _fit_model(t_texts: list[str], t_labels: list[int], e_texts: list[str], e_labels: list[int], tag: str) -> SetFitModel:
        train_ds = Dataset.from_dict({"text": t_texts, "label": t_labels})
        eval_ds = Dataset.from_dict({"text": e_texts, "label": e_labels})
        m = SetFitModel.from_pretrained(args.model_name)
        t_args = TrainingArguments(
            output_dir=str(out_dir / f"checkpoints-{tag}"),
            num_iterations=20,
            num_epochs=1,
            seed=args.seed,
            report_to="none",
        )
        tr = Trainer(model=m, args=t_args, train_dataset=train_ds, eval_dataset=eval_ds)
        tr.train()
        return m

    if args.cv_folds >= 2:
        skf = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
        oof_probs = np.zeros(len(texts), dtype=np.float64)
        all_texts_arr = np.asarray(texts, dtype=object)
        all_labels_arr = np.asarray(labels, dtype=int)
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(all_texts_arr, all_labels_arr)):
            fold_model = _fit_model(
                all_texts_arr[tr_idx].tolist(),
                all_labels_arr[tr_idx].tolist(),
                all_texts_arr[va_idx].tolist(),
                all_labels_arr[va_idx].tolist(),
                tag=f"cv{fold_idx}",
            )
            pos_idx = list(fold_model.model_head.classes_).index(1)
            oof_probs[va_idx] = np.asarray(
                fold_model.predict_proba(all_texts_arr[va_idx].tolist()), dtype=np.float64
            )[:, pos_idx]
        sweep_rows, chosen_threshold = sweep_thresholds(all_labels_arr, oof_probs)
        model = _fit_model(texts, labels, eval_texts, eval_labels, tag="full")
    else:
        model = _fit_model(train_texts, train_labels, eval_texts, eval_labels, tag="split")
        raw_probs = model.predict_proba(eval_texts)
        pos_idx = list(model.model_head.classes_).index(1)
        probs = np.asarray(raw_probs, dtype=np.float64)[:, pos_idx]
        y_true = np.asarray(eval_labels, dtype=int)
        sweep_rows, chosen_threshold = sweep_thresholds(y_true, probs)
        if args.train_full:
            model = _fit_model(texts, labels, eval_texts, eval_labels, tag="full")
    print("\nThreshold Sweep (held-out eval split):")
    print(f"{'Thresh':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'Pred+':>5}")
    print("-" * 41)
    for r in sweep_rows:
        marker = " *" if r["threshold"] == chosen_threshold else ""
        print(
            f"{r['threshold']:6.2f} | {r['precision']:6.3f} | "
            f"{r['recall']:6.3f} | {r['f1']:6.3f} | {r['positives']:5d}{marker}"
        )
    print(f"\nSelected precision-first default threshold: {chosen_threshold:.2f}")

    model_dir = out_dir / "setfit-model"
    model.save_pretrained(str(model_dir))
    metrics_path = out_dir / "train_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "backbone": args.model_name,
                "seed": args.seed,
                "train_size": len(train_texts),
                "eval_size": len(eval_texts),
                "chosen_threshold": chosen_threshold,
                "sweep": sweep_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved trained SetFit model to {model_dir}")
    print(f"Saved training metrics to {metrics_path}")


if __name__ == "__main__":
    main()
