"""Create a Task 1 prediction file using Task 2 decisions for paired samples.

For a Task 1 pair that appears in Task 2:
- Task 2 predicts evidence_id_1 -> Task 1 labels are Supported/Refuted.
- Task 2 predicts evidence_id_2 -> Task 1 labels are Refuted/Supported.

Task 1 samples that cannot be mapped to a Task 2 pair keep the original Task 1
pipeline prediction. The script uses only fields available in formal data:
claim text and evidence image paths.
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path


TASK2_TO_TASK1 = {
    "evidence_id_1": ("Supported", "Refuted"),
    "evidence_id_2": ("Refuted", "Supported"),
}


def load_json(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def dump_json(path: Path, data: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def norm_claim(text: str) -> str:
    return " ".join((text or "").split()).lower()


def norm_path(text: str) -> str:
    return (text or "").replace("\\", "/").lower()


def row_id(row: dict) -> str:
    return row.get("claim_id") or row.get("sample_id") or ""


def build_task1_index(task1_rows: list[dict]) -> dict[tuple[str, str], str]:
    index: dict[tuple[str, str], str] = {}
    duplicates = []
    for row in task1_rows:
        claim_id = row.get("claim_id")
        key = (norm_claim(row.get("claim", "")), norm_path(row.get("evi_path", "")))
        if not claim_id:
            raise ValueError(f"Task 1 row missing claim_id: {row}")
        if key in index:
            duplicates.append((key, index[key], claim_id))
        index[key] = claim_id
    if duplicates:
        first = duplicates[:5]
        raise ValueError(f"Duplicate Task 1 claim/evidence keys: {first}")
    return index


def evaluate_if_possible(task1_rows: list[dict], predictions: dict[str, str]) -> dict[str, object] | None:
    if not task1_rows or "label" not in task1_rows[0]:
        return None

    total = len(task1_rows)
    correct = sum(predictions.get(row["claim_id"]) == row["label"] for row in task1_rows)

    pair_total = 0
    pair_correct = 0
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in task1_rows:
        pair_id = row.get("claim_id_pair")
        if pair_id:
            groups[pair_id].append(row)
    for rows in groups.values():
        if len(rows) != 2:
            continue
        pair_total += 1
        if all(predictions.get(row["claim_id"]) == row["label"] for row in rows):
            pair_correct += 1

    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "pair_accuracy": pair_correct / pair_total if pair_total else None,
        "pair_correct": pair_correct,
        "pair_total": pair_total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Task 1 hybrid predictions from Task 1 + Task 2 outputs."
    )
    parser.add_argument("--task1-data", type=Path, required=True)
    parser.add_argument("--task2-data", type=Path, required=True)
    parser.add_argument("--task1-pred", type=Path, required=True)
    parser.add_argument("--task2-pred", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any Task 2 evidence cannot be mapped back to Task 1.",
    )
    args = parser.parse_args()

    task1_rows = load_json(args.task1_data)
    task2_rows = load_json(args.task2_data)
    task1_preds = load_json(args.task1_pred)
    task2_preds = load_json(args.task2_pred)

    task1_index = build_task1_index(task1_rows)
    task1_pred_by_id = {row["claim_id"]: copy.deepcopy(row) for row in task1_preds}
    task2_pred_by_id = {row["sample_id"]: row for row in task2_preds}

    missing_task1_predictions = [
        row["claim_id"] for row in task1_rows if row["claim_id"] not in task1_pred_by_id
    ]
    if missing_task1_predictions:
        raise ValueError(
            "Task 1 predictions are missing IDs, first missing: "
            f"{missing_task1_predictions[:10]}"
        )

    predictions = {row["claim_id"]: task1_pred_by_id[row["claim_id"]].get("pred_label") for row in task1_rows}
    converted_claim_ids: set[str] = set()
    missing_mappings = []
    invalid_task2_labels = []

    for sample in task2_rows:
        sample_id = sample.get("sample_id")
        task2_pred = task2_pred_by_id.get(sample_id)
        if not task2_pred:
            missing_mappings.append((sample_id, "missing_task2_prediction"))
            continue
        task2_label = task2_pred.get("pred_label")
        if task2_label not in TASK2_TO_TASK1:
            invalid_task2_labels.append((sample_id, task2_label))
            continue

        claim = norm_claim(sample.get("claim", ""))
        id1 = task1_index.get((claim, norm_path(sample.get("evidence_id_1", ""))))
        id2 = task1_index.get((claim, norm_path(sample.get("evidence_id_2", ""))))
        if not id1 or not id2:
            missing_mappings.append((sample_id, id1, id2))
            continue

        label1, label2 = TASK2_TO_TASK1[task2_label]
        predictions[id1] = label1
        predictions[id2] = label2
        converted_claim_ids.update((id1, id2))

    if invalid_task2_labels:
        raise ValueError(f"Invalid Task 2 labels, first invalid: {invalid_task2_labels[:10]}")
    if missing_mappings and args.strict:
        raise ValueError(f"Missing Task 2 to Task 1 mappings, first missing: {missing_mappings[:10]}")

    hybrid_rows = []
    for row in task1_rows:
        claim_id = row["claim_id"]
        pred_row = task1_pred_by_id[claim_id]
        pred_row["pred_label"] = predictions[claim_id]
        pred_row["task1_hybrid_from_task2"] = {
            "enabled": True,
            "source": "task2_pair" if claim_id in converted_claim_ids else "task1_pipeline",
        }
        hybrid_rows.append(pred_row)

    dump_json(args.output, hybrid_rows)

    dist = Counter(row["pred_label"] for row in hybrid_rows)
    source_dist = Counter(row["task1_hybrid_from_task2"]["source"] for row in hybrid_rows)
    evaluation = evaluate_if_possible(task1_rows, predictions)

    print(f"Wrote hybrid Task 1 predictions: {args.output}")
    print(f"Rows: {len(hybrid_rows)}")
    print(f"Label distribution: {dict(sorted(dist.items()))}")
    print(f"Source distribution: {dict(sorted(source_dist.items()))}")
    print(f"Task 2 samples used: {len(converted_claim_ids) // 2}/{len(task2_rows)}")
    if missing_mappings:
        print(f"Unmapped Task 2 samples: {len(missing_mappings)}; first: {missing_mappings[:5]}")
    if evaluation:
        print(
            "Dev accuracy: "
            f"{evaluation['correct']}/{evaluation['total']} = {evaluation['accuracy'] * 100:.2f}%"
        )
        if evaluation["pair_total"]:
            print(
                "Dev pair accuracy: "
                f"{evaluation['pair_correct']}/{evaluation['pair_total']} = "
                f"{evaluation['pair_accuracy'] * 100:.2f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
