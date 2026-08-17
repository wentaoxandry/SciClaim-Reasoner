#!/usr/bin/env python3
"""
Task 2: Claim Evidence Prediction
===================================
Identifies which of two evidence images (evidence_id_1 or evidence_id_2)
supports a scientific claim.

Pipeline per sample:
  A. Planner          -- rule-based plan (focus_type, context strategy, adversarial flag)
  B. EvidenceParser   -- both PNGs → structured KG with per-evidence sections
  C. ContextRetriever -- BM25 + caption-proximity context from paper
  D. Verifier         -- sub-claim decomposition + Steps 1-3 + self-correction

Output is saved under  output/<model-slug>/task2_predictions.json
so results from different backbone LLMs are automatically isolated.

Usage
-----
  python run_task2.py
  python run_task2.py --model microsoft/Phi-3.5-vision-instruct
  python run_task2.py --model OpenGVLab/InternVL2_5-8B
  python run_task2.py --model llava-hf/llava-v1.6-mistral-7b-hf
  python run_task2.py --model deepseek-ai/deepseek-vl2-small
  python run_task2.py --no-critic --samples 3
  python run_task2.py --max-samples 5   # debug
"""

import argparse
import json
import os
import sys
from pathlib import Path

from tqdm import tqdm

from backend import VLMBackend, model_to_slug
from config import AgentConfig, ModelConfig
from modules import (
    Planner,
    EvidenceParser,
    EvidenceComparator,
    ContextRetriever,
    Verifier,
)

# ── Evaluation ─────────────────────────────────────────────────────────────────
_EVAL_DIR = Path(__file__).parent / "eval_scripts" / "sciclaimeval-shared-task"
sys.path.insert(0, str(_EVAL_DIR))
from evaluation.eval_script import eval_task_2_accuracy  # noqa: E402

VALID_LABELS = ["evidence_id_1", "evidence_id_2"]


# ── Argument parsing ───────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SciClaimEval Task 2 – Claim Evidence Prediction")
    p.add_argument("--model",       default="Qwen/Qwen3.6-35B-A3B",
                   help="HuggingFace model ID served by vLLM")
    p.add_argument("--base-url",    default="http://localhost:8000/v1")
    p.add_argument("--api-key",     default="token-abc123")
    p.add_argument("--data-dir",    default="SOURCE/dataset_development/data")
    p.add_argument("--input-file",  default=None,
                   help="Input JSON (default: <data-dir>/dev_task2_release.json)")
    p.add_argument("--samples",     type=int,   default=3)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--no-critic",   action="store_true", help="Disable Critic module")
    p.add_argument("--no-comparator", action="store_true",
                   help="Disable Task 2 original-evidence discrepancy comparator")
    p.add_argument("--rag-top-k",   type=int,   default=3, help="BM25 paragraphs to retrieve")
    p.add_argument("--figure-parser-mode",
                   choices=["baseline", "claim_summary", "claim_qa"],
                   default="claim_qa",
                   help="How to parse figure evidence; table evidence is unchanged")
    p.add_argument("--output",      default=None,
                   help="Output JSON path (default: output/<model-slug>/task2_predictions.json)")
    p.add_argument("--no-eval",     action="store_true")
    p.add_argument("--max-samples", type=int, default=None)
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()

    slug       = model_to_slug(args.model)
    output     = args.output or f"output/{slug}/task2_predictions.json"
    data_dir   = Path(args.data_dir)
    input_file = args.input_file or str(data_dir / "dev_task2_release.json")

    mc = ModelConfig(model=args.model, api_key=args.api_key, base_url=args.base_url)
    ac = AgentConfig(
        num_samples=args.samples,
        temperature=args.temperature,
        enable_critic=not args.no_critic,
        rag_top_k=args.rag_top_k,
        figure_parser_mode=args.figure_parser_mode,
        enable_comparator=not args.no_comparator,
    )
    backend = VLMBackend(mc)

    planner    = Planner()
    ev_parser  = EvidenceParser()
    comparator = EvidenceComparator()
    retriever  = ContextRetriever()
    verifier   = Verifier()

    with open(input_file, encoding="utf-8") as f:
        dataset = json.load(f)
    if args.max_samples:
        dataset = dataset[: args.max_samples]

    os.makedirs(Path(output).parent, exist_ok=True)

    print(f"Model    : {mc.model}  [{slug}]")
    print(f"Samples  : {ac.num_samples}  |  Critic: {ac.enable_critic}  |  Comparator: {ac.enable_comparator}  |  Figure parser: {ac.figure_parser_mode}  |  RAG top-k: {ac.rag_top_k}")
    print(f"Data     : {input_file}  ({len(dataset)} samples)")
    print(f"Output   : {output}\n")

    predictions = []

    for sample in tqdm(dataset, desc="Task 2"):
        # Both images: first = evidence_id_1, second = evidence_id_2
        image_paths = [
            str(data_dir / sample["evidence_id_1"]),
            str(data_dir / sample["evidence_id_2"]),
        ]

        # A. Plan
        plan = planner.plan(sample)

        # B. Evidence Parser:
        #    Table and figure evidence both use PNG images only.
        #    Do not derive or pass official LaTeX/table-source files into prediction.
        kg_text = ev_parser.parse(backend, image_paths, sample["claim"], plan, ac,
                                   tex_paths=None, caption=sample.get("caption", ""))

        discrepancy_text = ""
        if ac.enable_comparator:
            discrepancy_text = comparator.compare(
                backend, sample, data_dir, image_paths, plan, ac
            )

        # C. Context Retriever
        context_text = retriever.retrieve(sample, data_dir, plan, top_k=ac.rag_top_k, config=ac)
        if (
            getattr(ac, "distill_other_sources_context", True)
            and sample.get("use_context", "").lower().strip() == "other sources"
        ):
            try:
                raw_context_text = context_text
                context_text = retriever.distill_neutral(
                    backend, sample, data_dir, raw_context_text, ac
                )
            except Exception as exc:
                print(f"\n  [WARN] Context distillation: {exc}")

        # D. Verifier
        label, conf, breakdown = verifier.verify(
            backend,
            sample,
            image_paths,
            kg_text,
            context_text,
            plan,
            ac,
            VALID_LABELS,
            task=2,
            discrepancy_text=discrepancy_text,
        )

        predictions.append({
            "sample_id":  sample["sample_id"],
            "pred_label": label,
            "focus_type": plan.focus_type,
            "confidence": breakdown,
            "modules": {
                "planner": {
                    "parse_strategy":  plan.parse_strategy,
                    "focus_type":      plan.focus_type,
                    "need_context":    plan.need_context,
                    "need_paper":      plan.need_paper,
                    "need_adversarial": plan.need_adversarial,
                    "has_negation":    plan.has_negation,
                },
                "evidence_parser":   kg_text,
                "evidence_comparator": discrepancy_text,
                "context_retriever": context_text,
                "verifier":          breakdown,
            },
        })

    with open(output, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(predictions)} predictions → {output}")

    if not args.no_eval:
        print("\n" + "=" * 50)
        print("Evaluation – Task 2")
        print("=" * 50)
        print("Accuracy   :", eval_task_2_accuracy(output, input_file))


if __name__ == "__main__":
    main()
