#!/usr/bin/env python3
"""Create fixed stratified train.jsonl (~80%) and eval.jsonl (~20%) splits."""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clearance_common import load_prompt_records, summarize_prompt_distribution  # noqa: E402


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _group_near_duplicates(
    records: list[dict[str, object]],
    *,
    jaccard_thresh: float = 0.55,
    seq_thresh: float = 0.72,
) -> list[list[dict[str, object]]]:
    """Group near-duplicate records (same lang/type/label) via union-find."""
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    tokens = [_token_set(str(r["text"])) for r in records]
    lowers = [str(r["text"]).lower() for r in records]

    for i in range(n):
        for j in range(i + 1, n):
            if records[i]["lang"] != records[j]["lang"] or records[i]["type"] != records[j]["type"]:
                continue
            ti, tj = tokens[i], tokens[j]
            union_sz = len(ti | tj)
            jacc = (len(ti & tj) / union_sz) if union_sz else 0.0
            if jacc >= jaccard_thresh:
                union(i, j)
                continue
            if jacc >= 0.35:
                if difflib.SequenceMatcher(None, lowers[i], lowers[j]).ratio() >= seq_thresh:
                    union(i, j)

    groups: dict[int, list[dict[str, object]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        groups[find(idx)].append(rec)
    return list(groups.values())


def stratified_group_split(
    records: list[dict[str, object]], *, eval_ratio: float = 0.2, seed: int = 42
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Split records into fixed train/eval sets stratified by (label, lang, type)."""
    rng = random.Random(seed)
    groups = _group_near_duplicates(records)

    # Bucket groups by their majority/primary (lang, type, label) stratum
    buckets: dict[tuple[str, str, int], list[list[dict[str, object]]]] = defaultdict(list)
    for grp in groups:
        stratum = (str(grp[0]["lang"]), str(grp[0]["type"]), int(grp[0]["label"]))
        buckets[stratum].append(grp)

    train_records: list[dict[str, object]] = []
    eval_records: list[dict[str, object]] = []

    for stratum in sorted(buckets):
        stratum_groups = buckets[stratum]
        rng.shuffle(stratum_groups)
        total_in_stratum = sum(len(g) for g in stratum_groups)
        target_eval = max(1, round(total_in_stratum * eval_ratio))

        eval_count = 0
        for grp in stratum_groups:
            if eval_count < target_eval and (eval_count + len(grp) <= target_eval + 1 or eval_count == 0):
                eval_records.extend(grp)
                eval_count += len(grp)
            else:
                train_records.extend(grp)

    return train_records, eval_records


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create fixed stratified train/eval splits.")
    parser.add_argument("--prompts", type=Path, default=Path("prompts.jsonl"))
    parser.add_argument("--train-out", type=Path, default=Path("train.jsonl"))
    parser.add_argument("--eval-out", type=Path, default=Path("eval.jsonl"))
    parser.add_argument("--eval-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records, dups = load_prompt_records(args.prompts)
    train_records, eval_records = stratified_group_split(
        records, eval_ratio=args.eval_ratio, seed=args.seed
    )
    _write_jsonl(args.train_out, train_records)
    _write_jsonl(args.eval_out, eval_records)

    print(f"Loaded {len(records)} unique records (skipped {dups} exact duplicates)")
    for name, subset in (("train.jsonl", train_records), ("eval.jsonl", eval_records)):
        summary = summarize_prompt_distribution(subset)
        print(f"{name}: {summary['total']} rows -> {Counter(summary['by_slice'])}")


if __name__ == "__main__":
    main()
