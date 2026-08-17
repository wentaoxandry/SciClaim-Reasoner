#!/usr/bin/env python3
"""Detect likely wrong Task 2 predictions from a single seed run.

This script intentionally uses only signals inside one prediction JSON file:
confidence values, position-consistency checks, critic issues, parse/retry flags,
and verifier text uncertainty. It does not compare against other random seeds or
ensemble outputs.

When a dev gold file is provided, it reports wrong-sample detection metrics:
detected count, TP, FP, FN, precision, recall, and F1.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


UNCERTAIN_WORDS = [
    "unclear",
    "ambiguous",
    "not clear",
    "difficult",
    "cannot determine",
    "both evidence",
    "both support",
    "contradict",
    "inconsistent",
    "however",
    "tie",
    "uncertain",
]


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def safe_float(value: Any, default: float = 1.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def extract_features(row: dict[str, Any]) -> dict[str, Any]:
    conf = row.get("confidence") or {}
    sampled = conf.get("step2_sampled_labels") or []
    sampled_counts = Counter(sampled)
    sampled_minority = 0
    if sampled:
        sampled_minority = len(sampled) - sampled_counts.most_common(1)[0][1]

    critic_issues = conf.get("critic_issues") or []
    text_fields = [
        "step1_response",
        "step1_retry_response",
        "step1_label_only_response",
        "task2_tiebreaker_response",
        "task2_swap_label_only_response",
        "task2_correction_retry_response",
        "task2_correction_label_only_response",
    ]
    verifier_text = " ".join(str(conf.get(k) or "") for k in text_fields).lower()

    step1_label = conf.get("step1_label")
    step2_label = conf.get("step2_majority_label")
    initial_label = conf.get("initial_label_for_review")
    majority_label = conf.get("majority_label_for_review")

    return {
        "final_conf": safe_float(conf.get("final_conf")),
        "agreement": safe_float(conf.get("agreement")),
        "verbal_conf": safe_float(conf.get("verbal_conf")),
        "pre_correction_conf": safe_float(conf.get("pre_correction_conf")),
        "position_agreement": safe_float(conf.get("task2_position_agreement")),
        "corrected": bool(conf.get("corrected")),
        "parse_failed": bool(conf.get("step1_parse_failed")),
        "retry_used": bool(conf.get("step1_retry_used")),
        "label_only_retry_used": bool(conf.get("step1_label_only_retry_used")),
        "position_inconsistent": conf.get("task2_position_consistent") is False,
        "tiebreaker_used": bool(conf.get("task2_tiebreaker_used")),
        "critic_count": len(critic_issues),
        "sampled_disagree": len(sampled_counts) > 1,
        "sampled_minority": sampled_minority,
        "sampled_empty": len(sampled) == 0,
        "step1_vs_step2_diff": bool(step1_label and step2_label and step1_label != step2_label),
        "initial_vs_majority_diff": bool(
            initial_label and majority_label and initial_label != majority_label
        ),
        "uncertain_hits": sum(verifier_text.count(word) for word in UNCERTAIN_WORDS),
    }


def risk_score(features: dict[str, Any]) -> tuple[float, list[str]]:
    """Seed22-dev-tuned, interpretable risk score.

    On seed22 dev Task2:
    - balanced threshold 5.5: detected 23, TP 13, FP 10, FN 6,
      precision 56.5%, recall 68.4%, F1 61.9%.
    - high_precision threshold 6.0: detected 11, TP 8, FP 3, FN 11,
      precision 72.7%, recall 42.1%, F1 53.3%.
    """

    score = 0.0
    reasons: list[str] = []

    if features["final_conf"] <= 0.75:
        score += 2.0
        reasons.append(f"final_conf<={features['final_conf']:.2f}")
    if features["agreement"] <= 0.75:
        score += 1.5
        reasons.append(f"agreement<={features['agreement']:.2f}")
    if features["position_agreement"] <= 0.50 or features["position_inconsistent"]:
        score += 1.5
        reasons.append("position_inconsistent")
    if features["corrected"]:
        score += 1.0
        reasons.append("corrected")
    if features["parse_failed"]:
        score += 0.8
        reasons.append("parse_failed")
    if features["critic_count"] >= 2:
        score += 0.7
        reasons.append(f"critic_count={features['critic_count']}")
    if features["sampled_disagree"]:
        score += 1.0
        reasons.append("sampled_labels_disagree")
    if features["step1_vs_step2_diff"] or features["initial_vs_majority_diff"]:
        score += 1.0
        reasons.append("internal_label_disagreement")
    if features["uncertain_hits"] >= 3:
        score += 0.5
        reasons.append(f"uncertain_text_hits={features['uncertain_hits']}")

    return score, reasons


def load_gold(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    rows = load_json(path)
    return {row["sample_id"]: row["label"] for row in rows}


def metrics(records: list[dict[str, Any]]) -> dict[str, float | int]:
    tp = sum(1 for r in records if r["detected"] and r.get("is_wrong") is True)
    fp = sum(1 for r in records if r["detected"] and r.get("is_wrong") is False)
    fn = sum(1 for r in records if not r["detected"] and r.get("is_wrong") is True)
    detected = tp + fp
    precision = tp / detected if detected else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "detected": detected,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def write_csv(path: Path, records: list[dict[str, Any]], include_gold: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "sample_id",
        "pred_label",
        "risk_score",
        "detected",
        "reasons",
        "final_conf",
        "agreement",
        "position_agreement",
        "critic_count",
        "corrected",
        "parse_failed",
        "tiebreaker_used",
    ]
    if include_gold:
        fields.extend(["gold_label", "is_wrong"])
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field, "") for field in fields})


def write_md(path: Path, records: list[dict[str, Any]], mode: str, threshold: float, eval_metrics: dict[str, Any] | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    detected = [r for r in records if r["detected"]]
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# Task 2 Single-Run Wrong-Sample Detection\n\n")
        f.write("This report uses only internal signals from one prediction file. It does not use other seed runs or ensemble disagreement.\n\n")
        f.write(f"- mode: `{mode}`\n")
        f.write(f"- threshold: `{threshold}`\n")
        f.write(f"- detected samples: `{len(detected)}`\n\n")
        if eval_metrics is not None:
            f.write("## Dev detection metrics\n\n")
            f.write("| detected | TP | FP | FN | precision | recall | F1 |\n")
            f.write("|---:|---:|---:|---:|---:|---:|---:|\n")
            f.write(
                f"| {eval_metrics['detected']} | {eval_metrics['tp']} | {eval_metrics['fp']} | {eval_metrics['fn']} | "
                f"{eval_metrics['precision']:.4f} | {eval_metrics['recall']:.4f} | {eval_metrics['f1']:.4f} |\n\n"
            )
        f.write("## Detected candidates\n\n")
        f.write("| sample_id | pred_label | risk_score | reasons |\n")
        f.write("|---|---|---:|---|\n")
        for r in detected:
            f.write(f"| `{r['sample_id']}` | `{r['pred_label']}` | {r['risk_score']:.2f} | {r['reasons']} |\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect likely wrong Task 2 predictions from a single run.")
    parser.add_argument("--pred", type=Path, required=True, help="Task2 prediction JSON for one seed/run.")
    parser.add_argument("--gold", type=Path, default=None, help="Optional dev gold JSON for evaluation.")
    parser.add_argument("--out-csv", type=Path, required=True, help="Output CSV path.")
    parser.add_argument("--out-md", type=Path, default=None, help="Optional Markdown report path.")
    parser.add_argument(
        "--mode",
        choices=["balanced", "high_precision"],
        default="balanced",
        help="balanced uses threshold 5.5; high_precision uses threshold 6.0.",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override risk-score threshold.")
    args = parser.parse_args()

    threshold = args.threshold
    if threshold is None:
        threshold = 6.0 if args.mode == "high_precision" else 5.5

    gold = load_gold(args.gold)
    rows = load_json(args.pred)
    records: list[dict[str, Any]] = []
    for row in rows:
        features = extract_features(row)
        score, reasons = risk_score(features)
        sample_id = row["sample_id"]
        record: dict[str, Any] = {
            "sample_id": sample_id,
            "pred_label": row["pred_label"],
            "risk_score": score,
            "detected": score >= threshold,
            "reasons": "; ".join(reasons),
            **features,
        }
        if gold is not None:
            record["gold_label"] = gold[sample_id]
            record["is_wrong"] = row["pred_label"] != gold[sample_id]
        records.append(record)

    records.sort(key=lambda r: (-float(r["risk_score"]), str(r["sample_id"])))
    eval_metrics = metrics(records) if gold is not None else None
    write_csv(args.out_csv, records, include_gold=gold is not None)
    if args.out_md is not None:
        write_md(args.out_md, records, args.mode, threshold, eval_metrics)

    print(f"Wrote CSV: {args.out_csv}")
    if args.out_md is not None:
        print(f"Wrote Markdown: {args.out_md}")
    print(f"Mode: {args.mode}; threshold: {threshold}")
    print(f"Detected: {sum(1 for r in records if r['detected'])}/{len(records)}")
    if eval_metrics is not None:
        print(
            "Metrics: "
            f"TP={eval_metrics['tp']} FP={eval_metrics['fp']} FN={eval_metrics['fn']} "
            f"precision={eval_metrics['precision']:.4f} "
            f"recall={eval_metrics['recall']:.4f} "
            f"F1={eval_metrics['f1']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
