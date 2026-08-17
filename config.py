"""
Configuration for the SciClaimEval agent.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """VLM backend configuration (vLLM OpenAI-compatible API).

    Supported models (all open-source, Apache 2.0 / MIT, fit on 16 GB GPU):
      Qwen/Qwen3.6-35B-A3B               (Alibaba, Apache 2.0)
      microsoft/Phi-3.5-vision-instruct   (Microsoft, MIT)
      OpenGVLab/InternVL2_5-8B            (Shanghai AI Lab, MIT)
      llava-hf/llava-v1.6-mistral-7b-hf  (Academic, Apache 2.0)  [fp16, max_model_len=2048]
      deepseek-ai/deepseek-vl2-tiny       (DeepSeek, DeepSeek License)
    """
    model:    str = "Qwen/Qwen3.6-35B-A3B"
    api_key:  str = "token-abc123"   # vLLM accepts any non-empty string
    base_url: str = "http://localhost:8000/v1"


@dataclass
class AgentConfig:
    """Agent pipeline behavior configuration."""

    # Self-consistency: number of diverse samples for Step 2
    num_samples: int = 3

    # Base temperature; consistency samples use temperature + 0.3
    temperature: float = 0.7

    # Step 1 reasoning + self-correction: needs full chain-of-thought + sub-claim decomposition
    max_tokens: int = 8192

    # EvidenceParser: structured KG output (headers, values, observations)
    parser_max_tokens: int = 3072

    # Figure parser: for high-risk visual comparison/trend/ranking claims, retry
    # with a compact fixed structure if visual mapping fields are missing.
    enable_visual_mapping_retry: bool = True
    visual_mapping_retry_max_tokens: int = 1536

    # Figure evidence parser ablation:
    #   baseline      -> structured axis/legend/datapoint extraction
    #   claim_summary -> claim-conditioned natural-language evidence summary
    #   claim_qa      -> claim-conditioned visual questions and answers
    # Tables always use the baseline LaTeX/table parser.
    figure_parser_mode: str = "baseline"

    # Step 2 self-consistency: each sample only needs LABEL + CONFIDENCE, not full reasoning
    consistency_max_tokens: int = 384

    # Step 3 Critic: JSON output {issues, confidence_adjustment} -- short but structured
    critic_max_tokens: int = 1024

    # Context distillation ablation: neutral notes only, text-only LLM call.
    context_distill_max_tokens: int = 512

    # Context retrieval: strengthen only use_context=other sources samples.
    other_sources_top_k: int = 6
    distill_other_sources_context: bool = True

    # Task 2 original-evidence discrepancy comparator.
    # Compares the two raw evidence items and returns auxiliary hints only.
    enable_comparator: bool = True
    comparator_max_tokens: int = 1024

    # Enable the adversarial Critic module (Step 3)
    # Note: Critic is also gated by plan.need_adversarial (skipped for descriptive claims)
    enable_critic: bool = True

    # BM25 RAG: number of paragraphs to retrieve from the paper
    rag_top_k: int = 3

    # Self-correction: trigger if final_conf < threshold OR label_s1 != majority_label
    correction_threshold: float = 0.6

    # Task 2: run Step 1 twice with swapped image order to detect & reduce position bias
    debias_task2: bool = True

    # Task 2: when original-order and swapped-order checks disagree, run a
    # deterministic claim-critical tie-breaker before the generic correction.
    enable_task2_tiebreaker: bool = True
    task2_tiebreaker_max_tokens: int = 4096

    # TableReasoner: symbolic numeric verification for table claims (Task 1 only).
    # Adds 1 LLM call per numeric table sample (comparison/ranking/metric_value/numeric_fact).
    enable_symbolic: bool = True

    # Symbolic policy for ablation:
    #   none                 -> do not run TableReasoner
    #   all                  -> original good behavior
    #   table_metric_value   -> only table metric_value claims
    #   table_metric_numeric -> table metric_value + numeric_fact claims
    symbolic_policy: str = "none"

    # Verifier prompt ablation:
    #   standard             -> original good verifier
    #   symbolic_cautious    -> tell verifier symbolic output is auxiliary, not decisive
    #   symmetric            -> add balanced support/contradiction checking
    #   comparison_decompose -> for comparison claims, force explicit
    #                           subject/comparator/metric/direction/scope checks
    verifier_mode: str = "standard"

    # Optional pair-level LLM adjudicator. This does not use claim_id_pair and
    # does not force one Supported/one Refuted; it only re-checks samples that
    # naturally share identical claim text and currently receive the same label.
    enable_pair_adjudicator: bool = False

    # Pair adjudicator accept rule:
    #   direct       -> accept any valid labels returned by adjudicator
    #   conservative -> accept only when the adjudicator itself returns
    #                   different labels for the two same-claim evidence items
    #   conservative_no_comparison -> conservative, but reject comparison claims
    pair_adjudicator_mode: str = "direct"

    # Pair adjudicator safety knobs. Disagreement pairs are audit-only by
    # default: they are checked and logged when risky, but labels are not
    # overwritten, avoiding regressions on already separated pairs.
    audit_pair_disagreements: bool = True
    pair_risk_conf_threshold: float = 0.6
    pair_adjudicator_min_confidence: float = 0.0
