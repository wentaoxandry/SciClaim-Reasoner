#!/usr/bin/env python3
"""
Task 1: Claim Label Prediction
===============================
Predicts whether a scientific claim is Supported or Refuted by visual evidence.

Pipeline per sample:
  A. Planner          -- rule-based plan (focus_type, context strategy, adversarial flag)
  B. EvidenceParser   -- PNG → structured KG (goal-directed, claim-focused)
  C. ContextRetriever -- BM25 + caption-proximity context from paper
  D. Verifier         -- sub-claim decomposition + Steps 1-3 + self-correction

Output is saved under  output/<model-slug>/task1_predictions.json
so results from different backbone LLMs are automatically isolated.

Usage
-----
  python run_task1.py
  python run_task1.py --model microsoft/Phi-3.5-vision-instruct
  python run_task1.py --model OpenGVLab/InternVL2_5-8B
  python run_task1.py --model llava-hf/llava-v1.6-mistral-7b-hf
  python run_task1.py --model deepseek-ai/deepseek-vl2-small
  python run_task1.py --no-critic --samples 3
  python run_task1.py --max-samples 5   # debug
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
    ContextRetriever,
    TableReasoner,
    Verifier,
    PairLLMAdjudicator,
)

# ── Evaluation ─────────────────────────────────────────────────────────────────
_EVAL_DIR = Path(__file__).parent / "eval_scripts" / "sciclaimeval-shared-task"
sys.path.insert(0, str(_EVAL_DIR))
from evaluation.eval_script import eval_task_1_individual, eval_task_1_pair  # noqa: E402

VALID_LABELS = ["Supported", "Refuted"]


def _should_run_symbolic(plan, policy: str) -> bool:
    if policy == "none":
        return False
    if plan.parse_strategy != "table":
        return False
    if policy == "all":
        return True
    if policy == "table_metric_value":
        return plan.focus_type == "metric_value"
    if policy == "table_metric_numeric":
        return plan.focus_type in {"metric_value", "numeric_fact"}
    return False


# ── Argument parsing ───────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SciClaimEval Task 1 – Claim Label Prediction")
    p.add_argument("--model",       default="Qwen/Qwen3.6-35B-A3B",
                   help="HuggingFace model ID served by vLLM")
    p.add_argument("--base-url",    default="http://localhost:8000/v1")
    p.add_argument("--api-key",     default="token-abc123")
    p.add_argument("--data-dir",    default="SOURCE/dataset_development/data")
    p.add_argument("--input-file",  default=None,
                   help="Input JSON (default: <data-dir>/dev_task1_release.json)")
    p.add_argument("--samples",     type=int,   default=3)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--no-critic",   action="store_true", help="Disable Critic module")
    p.add_argument("--no-symbolic", action="store_true", help="Disable TableReasoner symbolic verification")
    p.add_argument("--symbolic-policy",
                   choices=["none", "all", "table_metric_value", "table_metric_numeric"],
                   default="none",
                   help="Ablation policy for TableReasoner symbolic verification")
    p.add_argument("--verifier-mode",
                   choices=["standard", "symbolic_cautious", "symmetric", "comparison_decompose"],
                   default="standard",
                   help="Ablation mode for verifier prompting")
    p.add_argument("--pair-adjudicator", action="store_true",
                   help="Run non-forcing same-claim pair-level LLM adjudicator")
    p.add_argument("--pair-adjudicator-mode",
                   choices=["direct", "conservative", "conservative_no_comparison"],
                   default="direct",
                   help="How to accept pair adjudicator labels")
    p.add_argument("--no-pair-comparator", action="store_true",
                   help="Disable original-evidence difference report inside pair adjudicator")
    p.add_argument("--context-mode", choices=["normal", "none"], default="normal",
                   help="Use retrieved context normally, or remove context before verifier")
    p.add_argument("--context-policy",
                   choices=["baseline", "use_context_field"],
                   default="baseline",
                   help="How to construct Task 1 context before verifier")
    p.add_argument("--context-transform",
                   choices=["none", "distill_neutral"],
                   default="none",
                   help="Optional LLM transform applied after context retrieval")
    p.add_argument("--figure-parser-mode",
                   choices=["baseline", "claim_summary", "claim_qa"],
                   default="baseline",
                   help="How to parse figure evidence; table evidence is unchanged")
    p.add_argument("--rag-top-k",   type=int,   default=3, help="BM25 paragraphs to retrieve")
    p.add_argument("--output",      default=None,
                   help="Output JSON path (default: output/<model-slug>/task1_predictions.json)")
    p.add_argument("--no-eval",     action="store_true")
    p.add_argument("--max-samples", type=int, default=None)
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()

    slug       = model_to_slug(args.model)
    output     = args.output or f"output/{slug}/task1_predictions.json"
    data_dir   = Path(args.data_dir)
    input_file = args.input_file or str(data_dir / "dev_task1_release.json")

    mc = ModelConfig(model=args.model, api_key=args.api_key, base_url=args.base_url)
    symbolic_policy = "none" if args.no_symbolic else args.symbolic_policy
    ac = AgentConfig(
        num_samples=args.samples,
        temperature=args.temperature,
        enable_critic=not args.no_critic,
        rag_top_k=args.rag_top_k,
        enable_symbolic=symbolic_policy != "none",
        symbolic_policy=symbolic_policy,
        verifier_mode=args.verifier_mode,
        figure_parser_mode=args.figure_parser_mode,
        enable_pair_adjudicator=args.pair_adjudicator,
        pair_adjudicator_mode=args.pair_adjudicator_mode,
        enable_comparator=not args.no_pair_comparator,
    )
    backend = VLMBackend(mc)

    planner        = Planner()
    ev_parser      = EvidenceParser()
    retriever      = ContextRetriever()
    table_reasoner = TableReasoner()
    verifier       = Verifier()
    pair_adjudicator = PairLLMAdjudicator()

    with open(input_file, encoding="utf-8") as f:
        dataset = json.load(f)
    if args.max_samples:
        dataset = dataset[: args.max_samples]
    samples_by_id = {item["claim_id"]: item for item in dataset}

    os.makedirs(Path(output).parent, exist_ok=True)

    print(f"Model    : {mc.model}  [{slug}]")
    print(f"Samples  : {ac.num_samples}  |  Critic: {ac.enable_critic}  |  Symbolic policy: {ac.symbolic_policy}  |  Verifier: {ac.verifier_mode}  |  Figure parser: {ac.figure_parser_mode}  |  Pair adjudicator: {ac.enable_pair_adjudicator} ({ac.pair_adjudicator_mode}, comparator={ac.enable_comparator})  |  Context: {args.context_mode}/{args.context_policy}/{args.context_transform}  |  RAG top-k: {ac.rag_top_k}")
    print(f"Data     : {input_file}  ({len(dataset)} samples)")
    print(f"Output   : {output}\n")

    predictions = []

    for sample in tqdm(dataset, desc="Task 1"):
        img_path = [str(data_dir / sample["evi_path"])]

        # A. Plan
        plan = planner.plan(sample)

        # B. Evidence Parser:
        #    Table and figure evidence both use PNG images only.
        #    Do not pass official LaTeX/table-source files into prediction.
        kg_text = ev_parser.parse(backend, img_path, sample["claim"], plan, ac,
                                   tex_paths=None, caption=sample.get("caption", ""))

        # C. Context Retriever: BM25 + caption proximity
        context_text = retriever.retrieve(
            sample,
            data_dir,
            plan,
            top_k=ac.rag_top_k,
            policy=args.context_policy,
            config=ac,
        )
        if args.context_mode == "none":
            context_text = ""
        elif (
            args.context_transform == "distill_neutral"
            or (
                getattr(ac, "distill_other_sources_context", True)
                and sample.get("use_context", "").lower().strip() == "other sources"
            )
        ):
            try:
                raw_context_text = context_text
                context_text = retriever.distill_neutral(
                    backend, sample, data_dir, raw_context_text, ac
                )
            except Exception as exc:
                print(f"\n  [WARN] Context distillation: {exc}")

        # C2. TableReasoner: symbolic numeric verification for table claims.
        #     Appends a [Symbolic Verification] block to kg_text when applicable
        #     (comparison/ranking/metric_value/numeric_fact, table evidence only).
        #     Returns "" and is a no-op for figure evidence or descriptive claims.
        symbolic_block = ""
        if ac.enable_symbolic and _should_run_symbolic(plan, ac.symbolic_policy):
            symbolic_block = table_reasoner.reason(backend, sample, kg_text, plan, ac)
            if symbolic_block:
                kg_text = kg_text + symbolic_block

        # D. Verifier: sub-claim decomposition + Steps 1-3 + self-correction
        label, conf, breakdown = verifier.verify(
            backend, sample, img_path, kg_text, context_text, plan, ac, VALID_LABELS, task=1
        )

        predictions.append({
            "claim_id":   sample["claim_id"],
            "pred_label": label,
            "focus_type": plan.focus_type,
            "confidence":    breakdown,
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
                "context_retriever": context_text,
                "table_reasoner":    symbolic_block,
                "verifier":          breakdown,
            },
            "ablation": {
                "context_mode": args.context_mode,
                "context_policy": args.context_policy,
                "context_transform": args.context_transform,
                "critic": ac.enable_critic,
                "symbolic_policy": ac.symbolic_policy,
                "verifier_mode": ac.verifier_mode,
                "figure_parser_mode": ac.figure_parser_mode,
                "pair_adjudicator": ac.enable_pair_adjudicator,
                "pair_adjudicator_mode": ac.pair_adjudicator_mode,
                "pair_comparator": ac.enable_comparator,
            },
        })

    before_pair_output = None
    if ac.enable_pair_adjudicator:
        output_path = Path(output)
        before_pair_output = output_path.with_name(
            f"{output_path.stem}_before_pair_adjudicator{output_path.suffix}"
        )
        with open(before_pair_output, "w", encoding="utf-8") as f:
            json.dump(predictions, f, indent=2, ensure_ascii=False)
        print(
            f"\nSaved {len(predictions)} predictions before pair adjudicator "
            f"-> {before_pair_output}"
        )

        predictions = pair_adjudicator.adjudicate(
            backend, predictions, samples_by_id, data_dir, ac
        )

    with open(output, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(predictions)} predictions → {output}")

    if not args.no_eval:
        with open(input_file, encoding="utf-8") as f:
            gold = {item["claim_id"]: item["label"] for item in json.load(f)}
        pred_map = {p["claim_id"]: p["pred_label"] for p in predictions}
        correct = sum(1 for cid, lbl in gold.items() if pred_map.get(cid) == lbl)
        total   = len(gold)
        individual = eval_task_1_individual(output, input_file)
        pair       = eval_task_1_pair(output, input_file)

        print("\n" + "=" * 50)
        print("Evaluation – Task 1")
        print("=" * 50)
        print(f"Accuracy   : {correct}/{total} = {correct/total*100:.2f}%")
        print(f"Pair Acc   : {pair['pair_accuracy']}%  ({pair['correct_pairs']}/{pair['total_pairs']} pairs)")
        print(f"Precision  : {individual['precision']}%")
        print(f"Recall     : {individual['recall']}%")
        print(f"Macro F1   : {individual['macro_f1']}%")


if __name__ == "__main__":
    main()
