#!/usr/bin/env python3
"""Convert table PNG images to LaTeX with the VLM and compare to official .tex.

Purpose
-------
This is an audit/diagnostic script for the SciClaimEval table-image requirement.
It does not change pipeline predictions. For each table PNG in a Task 1 or
Task 2 dataset file, it:

1. Sends the mandatory PNG table image to the current OpenAI-compatible VLM
   backend, e.g. Qwen/Qwen3.6-35B-A3B served by vLLM.
2. Asks the model to transcribe the visible table into a compact LaTeX tabular.
3. Reads the official dataset .tex file only after generation.
4. Compares generated LaTeX against the official .tex with text similarity and
   numeric-token coverage.

Important: the official .tex content is never included in the model prompt.
It is only used for after-the-fact comparison.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

# Allow running from eval_scripts/ while importing project modules.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import VLMBackend  # noqa: E402
from config import ModelConfig  # noqa: E402


PROMPT = """You are transcribing a scientific table image.

Use ONLY the table image. Do not infer values from the claim, caption, filename,
or external knowledge.

Return a compact LaTeX table representation that preserves:
- row labels
- column labels
- numeric values exactly as visible
- bold/underline/star/significance markers when visible
- arrows, percentages, plus/minus signs, ranges, and negative signs

If a cell is unreadable, write [UNCLEAR]. If the image is not a table, write
NOT_A_TABLE.

Output only one fenced block:
```latex
...
```
"""


@dataclass
class TableItem:
    sample_id: str
    role: str
    png_rel_path: str
    png_abs_path: str
    tex_rel_path: str
    tex_abs_path: str


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def png_to_tex_rel(png_rel_path: str) -> str:
    return png_rel_path.replace("tables_png/", "tables/").rsplit(".", 1)[0] + ".tex"


def iter_table_items(rows: Iterable[dict[str, Any]], data_root: Path, task: int) -> list[TableItem]:
    items: list[TableItem] = []
    for row in rows:
        if task == 1:
            png_rel = row.get("evi_path", "")
            if not png_rel.startswith("tables_png/"):
                continue
            tex_rel = row.get("evi_path_original") or png_to_tex_rel(png_rel)
            items.append(
                TableItem(
                    sample_id=row["claim_id"],
                    role="task1_evidence",
                    png_rel_path=png_rel,
                    png_abs_path=str(data_root / png_rel),
                    tex_rel_path=tex_rel,
                    tex_abs_path=str(data_root / tex_rel),
                )
            )
        else:
            for role in ["evidence_id_1", "evidence_id_2"]:
                png_rel = row.get(role, "")
                if not png_rel.startswith("tables_png/"):
                    continue
                tex_rel = png_to_tex_rel(png_rel)
                items.append(
                    TableItem(
                        sample_id=row["sample_id"],
                        role=role,
                        png_rel_path=png_rel,
                        png_abs_path=str(data_root / png_rel),
                        tex_rel_path=tex_rel,
                        tex_abs_path=str(data_root / tex_rel),
                    )
                )
    return items

def iter_all_table_pngs(data_root: Path) -> list[TableItem]:
    """Return every unique table PNG under data_root/tables_png.

    This split-level mode avoids converting the same table twice when a PNG
    appears in both Task 1 and Task 2 inputs.
    """
    table_root = data_root / "tables_png"
    if not table_root.exists():
        raise FileNotFoundError(f"Missing table PNG root: {table_root}")

    items: list[TableItem] = []
    for png_path in sorted(table_root.rglob("*.png")):
        png_rel = png_path.relative_to(data_root).as_posix()
        tex_rel = png_to_tex_rel(png_rel)
        items.append(
            TableItem(
                sample_id=png_path.stem,
                role="table_png",
                png_rel_path=png_rel,
                png_abs_path=str(png_path),
                tex_rel_path=tex_rel,
                tex_abs_path=str(data_root / tex_rel),
            )
        )
    return items


def extract_latex_block(text: str) -> str:
    match = re.search(r"```(?:latex|tex)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def normalize_latex(text: str) -> str:
    text = re.sub(r"%.*", "", text)
    text = text.replace("\\\\", " \\\\ ")
    text = re.sub(r"\\(?:hline|toprule|midrule|bottomrule)\b", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def numeric_tokens(text: str) -> list[str]:
    # Handles -1.23, 45%, +3.0, .95, and simple ranges as separate numbers.
    return re.findall(r"[-+]?(?:\d+\.\d+|\d+|\.\d+)%?", text)


def multiset_overlap(a: list[str], b: list[str]) -> tuple[int, int, int, float, float]:
    from collections import Counter

    ca, cb = Counter(a), Counter(b)
    overlap = sum((ca & cb).values())
    precision = overlap / len(a) if a else 0.0
    recall = overlap / len(b) if b else 0.0
    return overlap, len(a), len(b), precision, recall


def compare_text(generated: str, official: str) -> dict[str, Any]:
    gen_norm = normalize_latex(generated)
    off_norm = normalize_latex(official)
    text_similarity = SequenceMatcher(None, gen_norm, off_norm).ratio()

    gen_nums = numeric_tokens(generated)
    off_nums = numeric_tokens(official)
    overlap, gen_n, off_n, num_precision, num_recall = multiset_overlap(gen_nums, off_nums)

    return {
        "text_similarity": text_similarity,
        "generated_numeric_count": gen_n,
        "official_numeric_count": off_n,
        "numeric_overlap": overlap,
        "numeric_precision": num_precision,
        "numeric_recall": num_recall,
    }


def safe_name(item: TableItem) -> str:
    return f"{item.sample_id}__{item.role}__{Path(item.png_rel_path).stem}"

def progress_line(index: int, total: int, item: TableItem, width: int = 30) -> str:
    if total <= 0:
        total = 1
    filled = int(width * index / total)
    bar = "#" * filled + "-" * (width - filled)
    pct = 100.0 * index / total
    return (
        f"[{bar}] {index:>5}/{total:<5} {pct:6.2f}% "
        f"{item.sample_id} {item.role}: {item.png_rel_path}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert table PNGs to LaTeX with the current VLM and compare to official .tex."
    )
    parser.add_argument("--input-json", type=Path, default=None, help="Task 1 or Task 2 dataset JSON.")
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset data root containing tables_png/ and tables/.")
    parser.add_argument("--task", type=int, choices=[1, 2], default=None)
    parser.add_argument(
        "--all-tables-from-data-root",
        action="store_true",
        help="Ignore --input-json/--task and process every unique PNG under data-root/tables_png.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="token-abc123")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of table images.")
    parser.add_argument(
        "--sample-ids",
        default="",
        help="Optional comma-separated sample/claim IDs to process.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing generated .tex files in output-dir/generated_latex.",
    )
    args = parser.parse_args()

    if args.all_tables_from_data_root:
        items = iter_all_table_pngs(args.data_root)
    else:
        if args.input_json is None or args.task is None:
            raise ValueError("--input-json and --task are required unless --all-tables-from-data-root is used")
        rows = load_json(args.input_json)
        items = iter_table_items(rows, args.data_root, args.task)
    if args.sample_ids.strip():
        wanted = {x.strip() for x in args.sample_ids.split(",") if x.strip()}
        items = [item for item in items if item.sample_id in wanted]
    if args.limit is not None:
        items = items[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated_dir = args.output_dir / "generated_latex"
    raw_dir = args.output_dir / "raw_model_outputs"
    generated_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    backend = VLMBackend(
        ModelConfig(model=args.model, base_url=args.base_url, api_key=args.api_key)
    )

    records: list[dict[str, Any]] = []
    jsonl_path = args.output_dir / "png_to_latex_comparison.jsonl"
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as out_f:
        for idx, item in enumerate(items, 1):
            png_path = Path(item.png_abs_path)
            tex_path = Path(item.tex_abs_path)
            gen_path = generated_dir / f"{safe_name(item)}.tex"
            raw_path = raw_dir / f"{safe_name(item)}.txt"

            if not png_path.exists():
                record = {**asdict(item), "error": "missing_png"}
                records.append(record)
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue
            if not tex_path.exists():
                record = {**asdict(item), "error": "missing_official_tex"}
                records.append(record)
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue

            print(progress_line(idx, len(items), item), flush=True)
            if args.skip_existing and gen_path.exists():
                generated = gen_path.read_text(encoding="utf-8")
                raw = raw_path.read_text(encoding="utf-8") if raw_path.exists() else generated
            else:
                messages = backend.build_messages(PROMPT, [str(png_path)])
                response = backend.chat(
                    messages,
                    temperature=0.0,
                    max_tokens=args.max_tokens,
                    n=1,
                    enable_thinking=False,
                )
                raw = response[0] if response else ""
                generated = extract_latex_block(raw)
                raw_path.write_text(raw + "\n", encoding="utf-8")
                gen_path.write_text(generated + "\n", encoding="utf-8")

            official = tex_path.read_text(encoding="utf-8", errors="replace")
            cmp_metrics = compare_text(generated, official)
            record = {
                **asdict(item),
                "generated_latex_path": str(gen_path),
                "raw_model_output_path": str(raw_path),
                **cmp_metrics,
            }
            records.append(record)
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

    valid = [r for r in records if "error" not in r]
    summary = {
        "input_json": str(args.input_json),
        "data_root": str(args.data_root),
        "task": args.task,
        "model": args.model,
        "base_url": args.base_url,
        "processed": len(records),
        "valid_compared": len(valid),
        "errors": [r for r in records if "error" in r],
        "mean_text_similarity": sum(r["text_similarity"] for r in valid) / len(valid) if valid else 0.0,
        "mean_numeric_precision": sum(r["numeric_precision"] for r in valid) / len(valid) if valid else 0.0,
        "mean_numeric_recall": sum(r["numeric_recall"] for r in valid) / len(valid) if valid else 0.0,
        "jsonl": str(jsonl_path),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\nSummary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
