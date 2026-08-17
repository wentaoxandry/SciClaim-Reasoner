"""
Pair-level LLM adjudicator without label-structure leakage.

This module does not read dataset pair identifiers and does not enforce one
Supported and one Refuted. It only groups samples that naturally share the
exact same claim text, then asks the model to independently re-check each
evidence item when the current labels are identical.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, List

from .evidence_comparator import EvidenceComparator

if TYPE_CHECKING:
    from backend import VLMBackend
    from config import AgentConfig


_MAX_BLOCK_CHARS = 2200

_PROMPT = """\
You are a scientific fact-checker. The same claim is paired with two different
visual evidence items. Decide independently whether each evidence item supports
or refutes the claim.

Important:
- Do not assume one item must be Supported and the other must be Refuted.
- Both items may receive the same label if the evidence warrants it.
- Use the images, structured evidence, and context. Do not rely on prior labels.
- First identify the claim-critical requirements, then check Evidence A and
  Evidence B separately against every requirement.
- If visual mapping is marked unclear for a critical entity, do not fill the
  gap with assumptions.

Claim: "{claim}"
Caption: "{caption}"

[Evidence A structured evidence]
{kg_a}

[Evidence A context]
{context_a}

[Evidence B structured evidence]
{kg_b}

[Evidence B context]
{context_b}

[Auxiliary evidence difference report]
This report compares the original evidence items. It is not ground truth and
must not be treated as a final label. Both evidence items may still be
Supported, both may still be Refuted, or they may differ. Use it only to decide
what to verify carefully in Evidence A and Evidence B.
{difference_report}

Return exactly these lines:
CRITICAL_REQUIREMENTS: <semicolon-separated requirements>
EVIDENCE_A_CHECK: <short support/refute basis>
EVIDENCE_B_CHECK: <short support/refute basis>
LABEL_A: Supported or Refuted
LABEL_B: Supported or Refuted
CONFIDENCE: <decimal between 0.0 and 1.0>
"""

_RETRY_PROMPT = """\
Your previous response did not include parseable LABEL_A and LABEL_B lines.
Re-check the two evidence items from scratch.

Important:
- Do not assume one item must be Supported and the other must be Refuted.
- Both items may receive the same label if the evidence warrants it.
- Put the most important direct comparison at the beginning.
- IMPORTANT_REASONING must be at most 5 short sentences.

Claim: "{claim}"
Caption: "{caption}"

[Evidence A structured evidence]
{kg_a}

[Evidence A context]
{context_a}

[Evidence B structured evidence]
{kg_b}

[Evidence B context]
{context_b}

[Auxiliary evidence difference report]
This report compares the original evidence items. It is not ground truth and
must not be treated as a final label. Both evidence items may still be
Supported, both may still be Refuted, or they may differ. Use it only to decide
what to verify carefully in Evidence A and Evidence B.
{difference_report}

IMPORTANT_REASONING:
1. <most important evidence comparison>

FINAL_PREDICTION:
LABEL_A: Supported or Refuted
LABEL_B: Supported or Refuted
CONFIDENCE: <decimal between 0.0 and 1.0>
"""

_LABEL_ONLY_RETRY_PROMPT = """\
The previous attempts failed to produce parseable pair labels.
Use the claim, structured evidence, context, and images to output only:

LABEL_A: Supported or Refuted
LABEL_B: Supported or Refuted
CONFIDENCE: <decimal between 0.0 and 1.0>
"""


def _short(text: str, max_chars: int = _MAX_BLOCK_CHARS) -> str:
    if not text:
        return "(none)"
    text = str(text)
    return text if len(text) <= max_chars else text[:max_chars] + "\n... [truncated]"


def _norm_claim(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _extract_pair_labels(text: str) -> tuple[str | None, str | None]:
    label_a = None
    label_b = None
    m_a = re.search(r"LABEL_A\s*:\s*(Supported|Refuted)", text, re.I)
    m_b = re.search(r"LABEL_B\s*:\s*(Supported|Refuted)", text, re.I)
    if m_a:
        label_a = "Supported" if m_a.group(1).lower() == "supported" else "Refuted"
    if m_b:
        label_b = "Supported" if m_b.group(1).lower() == "supported" else "Refuted"
    return label_a, label_b


def _extract_pair_confidence(text: str) -> float | None:
    m = re.search(r"CONFIDENCE\s*:\s*([0-9]*\.?[0-9]+)", text or "", re.I)
    if not m:
        return None
    try:
        return max(0.0, min(1.0, float(m.group(1))))
    except ValueError:
        return None


def _prediction_is_high_risk(pred: dict, threshold: float) -> bool:
    conf = pred.get("confidence", {}) or {}
    kg_text = pred.get("modules", {}).get("evidence_parser", "") or ""
    focus = pred.get("focus_type")
    return (
        float(conf.get("final_conf", 1.0) or 1.0) < threshold
        or bool(conf.get("corrected"))
        or bool(conf.get("step1_parse_failed"))
        or float(conf.get("agreement", 1.0) or 1.0) < 0.5
        or focus in {"trend", "comparison", "ranking"}
        or (
            "UNCLEAR_MAPPING:" in kg_text
            and "UNCLEAR_MAPPING: none" not in kg_text
            and "UNCLEAR_MAPPING: None" not in kg_text
        )
    )


def _build_prompt(
    template: str,
    sample_a: dict,
    pred_a: dict,
    pred_b: dict,
    difference_report: str = "",
) -> str:
    return template.format(
        claim=sample_a.get("claim", ""),
        caption=sample_a.get("caption", ""),
        kg_a=_short(pred_a.get("modules", {}).get("evidence_parser", "")),
        context_a=_short(pred_a.get("modules", {}).get("context_retriever", ""), 1200),
        kg_b=_short(pred_b.get("modules", {}).get("evidence_parser", "")),
        context_b=_short(pred_b.get("modules", {}).get("context_retriever", ""), 1200),
        difference_report=_short(difference_report, 1800),
    )


class PairLLMAdjudicator:
    """Re-check same-claim same-label pairs with a non-forcing LLM prompt."""

    def adjudicate(
        self,
        backend: "VLMBackend",
        predictions: List[dict],
        samples_by_id: dict,
        data_dir: Path,
        config: "AgentConfig",
    ) -> List[dict]:
        by_claim: dict[str, list[int]] = defaultdict(list)
        for idx, pred in enumerate(predictions):
            sample = samples_by_id.get(pred["claim_id"])
            if sample:
                by_claim[_norm_claim(sample.get("claim", ""))].append(idx)

        checked = 0
        changed = 0
        audited = 0
        comparator = EvidenceComparator()
        for indices in by_claim.values():
            if len(indices) != 2:
                continue
            i, j = indices
            pred_a, pred_b = predictions[i], predictions[j]
            same_pre_label = pred_a["pred_label"] == pred_b["pred_label"]
            if not same_pre_label and not (
                getattr(config, "audit_pair_disagreements", True)
                and (
                    _prediction_is_high_risk(pred_a, getattr(config, "pair_risk_conf_threshold", 0.6))
                    or _prediction_is_high_risk(pred_b, getattr(config, "pair_risk_conf_threshold", 0.6))
                )
            ):
                continue

            sample_a = samples_by_id.get(pred_a["claim_id"])
            sample_b = samples_by_id.get(pred_b["claim_id"])
            if not sample_a or not sample_b:
                continue

            image_paths = [
                str(data_dir / sample_a["evi_path"]),
                str(data_dir / sample_b["evi_path"]),
            ]
            difference_report = ""
            if getattr(config, "enable_comparator", True):
                difference_report = comparator.compare_task1_pair(
                    backend,
                    sample_a,
                    sample_b,
                    data_dir,
                    image_paths,
                    config,
                )

            prompt = _build_prompt(
                _PROMPT, sample_a, pred_a, pred_b, difference_report
            )

            resp = ""
            retry_response = None
            label_only_response = None
            retry_used = False
            label_only_retry_used = False
            pair_confidence = None
            try:
                messages = backend.build_messages(prompt, image_paths)
                resp = backend.chat(
                    messages,
                    temperature=0.1,
                    max_tokens=config.max_tokens,
                    n=1,
                )[0]
                label_a, label_b = _extract_pair_labels(resp)
                pair_confidence = _extract_pair_confidence(resp)
                if label_a is None or label_b is None:
                    retry_prompt = _build_prompt(
                        _RETRY_PROMPT,
                        sample_a,
                        pred_a,
                        pred_b,
                        difference_report,
                    )
                    retry_messages = backend.build_messages(retry_prompt, image_paths)
                    retry_response = backend.chat(
                        retry_messages,
                        temperature=0.1,
                        max_tokens=config.max_tokens,
                        n=1,
                    )[0]
                    retry_used = True
                    label_a, label_b = _extract_pair_labels(retry_response)
                    pair_confidence = _extract_pair_confidence(retry_response)
                if label_a is None or label_b is None:
                    label_only_prompt = _build_prompt(
                        _LABEL_ONLY_RETRY_PROMPT,
                        sample_a,
                        pred_a,
                        pred_b,
                        difference_report,
                    )
                    label_only_messages = backend.build_messages(label_only_prompt, image_paths)
                    label_only_response = backend.chat(
                        label_only_messages,
                        temperature=0.0,
                        max_tokens=512,
                        n=1,
                        enable_thinking=False,
                    )[0]
                    label_only_retry_used = True
                    label_a, label_b = _extract_pair_labels(label_only_response)
                    pair_confidence = _extract_pair_confidence(label_only_response)
            except Exception as exc:
                print(f"\n  [WARN] PairLLMAdjudicator: {exc}")
                continue

            before = (pred_a["pred_label"], pred_b["pred_label"])
            valid = label_a in {"Supported", "Refuted"} and label_b in {"Supported", "Refuted"}
            mode = getattr(config, "pair_adjudicator_mode", "direct")
            accepted = False
            reason = ""
            min_conf = getattr(config, "pair_adjudicator_min_confidence", 0.0)
            confidence_ok = pair_confidence is None or pair_confidence >= min_conf

            if valid and not same_pre_label:
                audited += 1
                reason = "diagnostic_only_different_prelabels"
            elif valid and not confidence_ok:
                reason = "rejected_low_pair_confidence"
            elif valid and mode in {"conservative", "conservative_no_comparison"}:
                focus_a = pred_a.get("focus_type")
                focus_b = pred_b.get("focus_type")
                blocked_comparison = (
                    mode == "conservative_no_comparison"
                    and "comparison" in {focus_a, focus_b}
                )
                if blocked_comparison:
                    reason = "rejected_comparison_focus"
                elif label_a != label_b:
                    pred_a["pred_label"] = label_a
                    pred_b["pred_label"] = label_b
                    accepted = True
                    reason = "accepted_different_labels"
                else:
                    reason = "rejected_same_labels"
            elif valid:
                pred_a["pred_label"] = label_a
                pred_b["pred_label"] = label_b
                accepted = True
                reason = "accepted_direct"
            else:
                reason = "rejected_invalid_output"

            checked += 1
            after = (pred_a["pred_label"], pred_b["pred_label"])
            if after != before:
                changed += 1

            pred_a["pair_adjudicator"] = {
                "enabled": True,
                "mode": mode,
                "same_pre_label": same_pre_label,
                "accepted": accepted,
                "reason": reason,
                "pre_pair_label": before[0],
                "suggested_label": label_a,
                "pair_confidence": pair_confidence,
                "post_pair_label": after[0],
                "changed": after[0] != before[0],
                "raw_response": _short(resp, 1000),
                "retry_used": retry_used,
                "retry_response": _short(retry_response, 1000) if retry_response else None,
                "label_only_retry_used": label_only_retry_used,
                "label_only_response": _short(label_only_response, 1000) if label_only_response else None,
                "evidence_difference": _short(difference_report, 1800) if difference_report else None,
            }
            pred_b["pair_adjudicator"] = {
                "enabled": True,
                "mode": mode,
                "same_pre_label": same_pre_label,
                "accepted": accepted,
                "reason": reason,
                "pre_pair_label": before[1],
                "suggested_label": label_b,
                "pair_confidence": pair_confidence,
                "post_pair_label": after[1],
                "changed": after[1] != before[1],
                "raw_response": _short(resp, 1000),
                "retry_used": retry_used,
                "retry_response": _short(retry_response, 1000) if retry_response else None,
                "label_only_retry_used": label_only_retry_used,
                "label_only_response": _short(label_only_response, 1000) if label_only_response else None,
                "evidence_difference": _short(difference_report, 1800) if difference_report else None,
            }

        if checked:
            print(f"\n  [PairLLMAdjudicator] Checked {checked} same-claim pairs; changed {changed} pair(s); audited {audited} disagreement pair(s).")
        return predictions
