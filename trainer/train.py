#!/usr/bin/env python3
"""Train multi-axis clearance models: lexical lang/type heads + SetFit vague detector."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset
from setfit import SetFitModel, Trainer, TrainingArguments
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clearance_common import (  # noqa: E402
    VALID_LANGS,
    VALID_TYPES,
    load_prompt_records,
    summarize_prompt_distribution,
)


def resolve_prefix(model_name: str, prefix: str | None) -> str:
    """Resolve input text prefix (auto-enables 'query: ' for e5 backbones)."""
    if prefix is not None:
        return prefix
    return "query: " if "e5" in model_name.lower() else ""


def apply_prefix(texts: list[str], prefix: str) -> list[str]:
    """Prepend prefix to texts when non-empty."""
    if not prefix:
        return texts
    return [f"{prefix}{t}" for t in texts]


def _serialize_vectorizer(vec: TfidfVectorizer) -> dict[str, object]:
    return {
        "analyzer": str(vec.analyzer),
        "ngram_range": [int(vec.ngram_range[0]), int(vec.ngram_range[1])],
        "lowercase": bool(vec.lowercase),
        "sublinear_tf": bool(vec.sublinear_tf),
        "vocab": {str(k): int(v) for k, v in vec.vocabulary_.items()},
        "idf": [float(x) for x in vec.idf_.tolist()],
    }


def serialize_tfidf_pipeline(pipeline: Pipeline) -> dict[str, object]:
    """Serialize a TF-IDF (+ optional FeatureUnion) + LogisticRegression pipeline to JSON."""
    vec_step = pipeline.named_steps["vec"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    if isinstance(vec_step, FeatureUnion):
        vectorizers = [_serialize_vectorizer(sub) for _, sub in vec_step.transformer_list]
    else:
        vectorizers = [_serialize_vectorizer(vec_step)]
    return {
        "classes": [str(c) for c in clf.classes_.tolist()],
        "coef": [[float(v) for v in row] for row in clf.coef_.tolist()],
        "intercept": [float(v) for v in clf.intercept_.tolist()],
        "vectorizers": vectorizers,
    }


def evaluate_lexical_classifier(
    name: str,
    pipeline: Pipeline,
    eval_texts: list[str],
    eval_labels: list[str],
    classes: tuple[str, ...],
) -> dict[str, object]:
    """Evaluate a lexical classifier on eval_texts and print accuracy, macro-F1, and confusion matrix."""
    preds = [str(p) for p in pipeline.predict(eval_texts)]
    acc = float(accuracy_score(eval_labels, preds))
    macro_f1 = float(f1_score(eval_labels, preds, labels=list(classes), average="macro", zero_division=0))
    cm = confusion_matrix(eval_labels, preds, labels=list(classes))

    print(f"\nLexical Classifier [{name}] (eval={len(eval_texts)}):")
    print(f"  accuracy={acc:.4f} | macro_f1={macro_f1:.4f}")
    header = "  " + f"{'true \\ pred':>12} | " + " | ".join(f"{c:>6}" for c in classes)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for i, cls in enumerate(classes):
        row_str = " | ".join(f"{int(cm[i, j]):6d}" for j in range(len(classes)))
        print(f"  {cls:>12} | {row_str}")

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "classes": list(classes),
        "confusion_matrix": cm.tolist(),
    }


def load_prompts(path: Path) -> list[dict[str, object]]:
    """Load, validate, and deduplicate multi-axis JSONL prompt records."""
    records, dups = load_prompt_records(path, allow_blank=True)
    summary = summarize_prompt_distribution(records)
    print(
        f"Audit {path}: total={summary['total']} (dups_skipped={dups}) | "
        f"lang={summary['by_lang']} | type={summary['by_type']} | label={summary['by_label']}"
    )
    return records


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    """Write multi-axis prompt records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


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


def compute_slice_metrics(
    eval_records: list[dict[str, object]],
    probs: np.ndarray,
    thresholds_by_type: dict[str, float],
) -> list[dict[str, object]]:
    """Compute per-(lang, type) evaluation metrics using each type's active threshold."""
    slices: list[dict[str, object]] = []
    pairs = sorted({(str(r["lang"]), str(r["type"])) for r in eval_records})
    for lang, ptype in pairs:
        idx = [
            i for i, r in enumerate(eval_records) if r["lang"] == lang and r["type"] == ptype
        ]
        y_sub = np.asarray([int(eval_records[i]["label"]) for i in idx], dtype=int)
        p_sub = probs[idx]
        thresh = float(thresholds_by_type[ptype])
        preds = (p_sub >= thresh).astype(int)
        slices.append(
            {
                "lang": lang,
                "type": ptype,
                "count": len(idx),
                "positives": int(y_sub.sum()),
                "threshold": thresh,
                "accuracy": float(accuracy_score(y_sub, preds)),
                "precision": float(precision_score(y_sub, preds, zero_division=0)),
                "recall": float(recall_score(y_sub, preds, zero_division=0)),
                "f1": float(f1_score(y_sub, preds, zero_division=0)),
            }
        )
    return slices


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-axis clearance detectors.")
    parser.add_argument("--prompts", "--train", dest="prompts", type=Path, default=Path("prompts.jsonl"))
    parser.add_argument(
        "--eval-prompts",
        "--eval",
        dest="eval_prompts",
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
    parser.add_argument("--model-name", type=str, default="intfloat/multilingual-e5-small")
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Optional SetFit input prefix (defaults to 'query: ' for e5 models, '' otherwise).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prefix = resolve_prefix(args.model_name, args.prefix)
    records = load_prompts(args.prompts)
    if args.eval_prompts is not None:
        eval_records = load_prompts(args.eval_prompts)
        eval_norms = {" ".join(str(r["text"]).strip().split()) for r in eval_records}
        train_records = [
            r for r in records if " ".join(str(r["text"]).strip().split()) not in eval_norms
        ]
    else:
        strata = [f"{r['lang']}|{r['type']}|{r['label']}" for r in records]
        train_records, eval_records = train_test_split(
            records,
            test_size=0.2,
            stratify=strata,
            random_state=args.seed,
        )

    texts = [str(r["text"]) for r in records]
    labels = [int(r["label"]) for r in records]
    train_texts = [str(r["text"]) for r in train_records]
    train_labels = [int(r["label"]) for r in train_records]
    eval_texts = [str(r["text"]) for r in eval_records]
    eval_labels = [int(r["label"]) for r in eval_records]

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = out_dir / "eval.jsonl"
    write_jsonl(eval_path, eval_records)
    print(
        f"Loaded {len(texts)} prompts -> train={len(train_texts)} "
        f"(pos={sum(train_labels)}), eval={len(eval_texts)} (pos={sum(eval_labels)})"
    )
    print(f"Backbone={args.model_name} | prefix={prefix!r}")
    print(f"Saved eval split to {eval_path}")

    # 1. Train and evaluate lexical classifiers (lang and type) on raw texts
    lang_pipeline = Pipeline(
        [
            ("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, random_state=args.seed)),
        ]
    )
    lang_pipeline.fit(train_texts, [str(r["lang"]) for r in train_records])
    lang_metrics = evaluate_lexical_classifier(
        "lang", lang_pipeline, eval_texts, [str(r["lang"]) for r in eval_records], VALID_LANGS
    )

    type_pipeline = Pipeline(
        [
            (
                "vec",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
                        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, random_state=args.seed)),
        ]
    )
    type_pipeline.fit(train_texts, [str(r["type"]) for r in train_records])
    type_metrics = evaluate_lexical_classifier(
        "type", type_pipeline, eval_texts, [str(r["type"]) for r in eval_records], VALID_TYPES
    )

    for axis, pipe in (("lang", lang_pipeline), ("type", type_pipeline)):
        with (out_dir / f"{axis}_pipeline.pkl").open("wb") as pf:
            pickle.dump(pipe, pf)
        (out_dir / f"{axis}_head.json").write_text(
            json.dumps(serialize_tfidf_pipeline(pipe), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # 2. Train and evaluate SetFit vague detector with prefix
    prefixed_all = apply_prefix(texts, prefix)
    prefixed_train = apply_prefix(train_texts, prefix)
    prefixed_eval = apply_prefix(eval_texts, prefix)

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
        all_texts_arr = np.asarray(prefixed_all, dtype=object)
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
        model = _fit_model(prefixed_all, labels, prefixed_eval, eval_labels, tag="full")
        eval_raw_probs = model.predict_proba(prefixed_eval)
        eval_pos_idx = list(model.model_head.classes_).index(1)
        eval_probs = np.asarray(eval_raw_probs, dtype=np.float64)[:, eval_pos_idx]
    else:
        model = _fit_model(prefixed_train, train_labels, prefixed_eval, eval_labels, tag="split")
        raw_probs = model.predict_proba(prefixed_eval)
        pos_idx = list(model.model_head.classes_).index(1)
        eval_probs = np.asarray(raw_probs, dtype=np.float64)[:, pos_idx]
        y_true = np.asarray(eval_labels, dtype=int)
        sweep_rows, chosen_threshold = sweep_thresholds(y_true, eval_probs)
        if args.train_full:
            model = _fit_model(prefixed_all, labels, prefixed_eval, eval_labels, tag="full")

    print("\nThreshold Sweep (held-out eval split, global):")
    print(f"{'Thresh':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'Pred+':>5}")
    print("-" * 41)
    for r in sweep_rows:
        marker = " *" if r["threshold"] == chosen_threshold else ""
        print(
            f"{r['threshold']:6.2f} | {r['precision']:6.3f} | "
            f"{r['recall']:6.3f} | {r['f1']:6.3f} | {r['positives']:5d}{marker}"
        )
    print(f"\nSelected precision-first global threshold: {chosen_threshold:.2f}")

    # Per-type threshold sweep on eval split
    eval_y = np.asarray(eval_labels, dtype=int)
    thresholds_by_type: dict[str, float] = {}
    sweeps_by_type: dict[str, list[dict[str, float]]] = {}
    print("\nThreshold Sweep by Type (held-out eval split):")
    for ptype in VALID_TYPES:
        idx = [i for i, r in enumerate(eval_records) if r["type"] == ptype]
        if not idx:
            thresholds_by_type[ptype] = chosen_threshold
            continue
        type_sweep, type_thresh = sweep_thresholds(eval_y[idx], eval_probs[idx])
        thresholds_by_type[ptype] = type_thresh
        sweeps_by_type[ptype] = type_sweep
        best_row = next(r for r in type_sweep if r["threshold"] == type_thresh)
        print(
            f"  type={ptype:<5} (n={len(idx):2d}, pos={int(eval_y[idx].sum()):2d}) -> "
            f"threshold={type_thresh:.2f} | prec={best_row['precision']:.3f} | "
            f"rec={best_row['recall']:.3f} | f1={best_row['f1']:.3f}"
        )

    slice_rows = compute_slice_metrics(eval_records, eval_probs, thresholds_by_type)
    print("\nPer-Slice Evaluation (lang, type) at active type threshold:")
    print(f"{'Lang':>4} | {'Type':<5} | {'N':>3} | {'Pos':>3} | {'Thr':>4} | {'Acc':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6}")
    print("-" * 64)
    for s in slice_rows:
        print(
            f"{s['lang']:>4} | {s['type']:<5} | {s['count']:3d} | {s['positives']:3d} | "
            f"{s['threshold']:4.2f} | {s['accuracy']:6.3f} | {s['precision']:6.3f} | "
            f"{s['recall']:6.3f} | {s['f1']:6.3f}"
        )

    model_dir = out_dir / "setfit-model"
    model.save_pretrained(str(model_dir))
    metrics_path = out_dir / "train_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "backbone": args.model_name,
                "prefix": prefix,
                "seed": args.seed,
                "train_size": len(train_texts),
                "eval_size": len(eval_texts),
                "chosen_threshold": chosen_threshold,
                "thresholds_by_type": thresholds_by_type,
                "sweep": sweep_rows,
                "sweeps_by_type": sweeps_by_type,
                "slices": slice_rows,
                "lexical": {
                    "lang": lang_metrics,
                    "type": type_metrics,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved trained SetFit model to {model_dir}")
    print(f"Saved lexical heads & pipelines (lang, type) to {out_dir}")
    print(f"Saved training metrics to {metrics_path}")


if __name__ == "__main__":
    main()
