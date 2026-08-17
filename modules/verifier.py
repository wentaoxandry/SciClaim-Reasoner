"""
D. Verifier -- core reasoning module (Steps 1-3 + self-correction).

Integrates:
  Step 1: Initial reasoning with sub-claim decomposition (temp=0.1)
  Step 2: Self-consistency estimation (temp=0.1, 3 perspective prompts)
  Step 3: CriticModule / devil's advocate (temp=0.2, conditional)
  Self-correction: triggered by low confidence or label disagreement

Key change from v1:
  - The structured KG from EvidenceParser is injected into Step 1 and
    correction prompts as a [Structured Evidence] block.
  - Step 1 prompt explicitly asks the model to decompose the claim into
    verifiable sub-claims before aggregating to a final verdict.
  - The Critic (Step 3) is only run when plan.need_adversarial == True,
    saving ~1 VLM call per ~33% of descriptive-type samples.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

from .utils import (
    DOMAIN_NAMES,
    extract_label_or_none,
    extract_verbal_confidence,
    extract_confidence_adjustment,
    extract_critic_issues,
)

if TYPE_CHECKING:
    from backend import VLMBackend
    from config import AgentConfig
    from .planner import Plan


# â”€â”€ Negation warning block â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_NEGATION_WARNING = """\

[NEGATION ALERT] This claim contains negation (e.g., "not", "does not", "fails to").
Pay close attention: "X does NOT outperform Y" is Supported ONLY if X <= Y in the evidence.
Double-check the polarity of every sub-claim before assigning a label."""

_DISCREPANCY_CAUTION = """\

[Auxiliary Evidence Discrepancy Comparator]
This report compares the original evidence items and may help identify what
changed between evidence_id_1 and evidence_id_2. It is not ground truth and it
must not be treated as a final label. Use it only as a hint, then verify every
claim-critical point against the structured evidence and images.
{discrepancy_text}"""

_TASK2_POSITION_TIEBREAKER = """\
You are resolving a Task 2 evidence-selection conflict. Image position is not
evidence. Ignore any prior verifier choices and decide independently from the
claim-critical facts in the original evidence IDs.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence in Original Evidence IDs]
{kg_text}{diff_block}

Instructions:
1. Break the claim into claim-critical requirements. Include required entities,
   metrics, values, direction, panel/subfigure, significance, and scope.
2. For each requirement, check evidence_id_1 and evidence_id_2 separately.
3. Each check must be one of MATCH, FAIL, or UNCLEAR, followed by the exact
   value, trend, mapping, panel, or visual cue that supports the check.
4. A critical FAIL should normally disqualify that evidence item. Do not choose
   an evidence item just because it is related or partially matching.
5. For negation claims, comparison claims, and "no significant difference"
   claims, explicitly verify the polarity/direction/significance.
6. If both evidence items are incomplete or ambiguous, still choose the better
   supported item, but set DECISION_STATUS to uncertain.

Return exactly this format:
CRITICAL_REQUIREMENTS:
1. <requirement>

REQUIREMENT_CHECKS:
R1:
- evidence_id_1: MATCH/FAIL/UNCLEAR - <exact value/mapping/panel/cue>
- evidence_id_2: MATCH/FAIL/UNCLEAR - <exact value/mapping/panel/cue>

EVIDENCE_ID_1_SUMMARY: <all_match / partial_match / critical_fail>
EVIDENCE_ID_2_SUMMARY: <all_match / partial_match / critical_fail>
DECISION_STATUS: decisive or uncertain

FINAL_LABEL: evidence_id_1 or evidence_id_2
CONFIDENCE: <decimal between 0.0 and 1.0>"""


# â”€â”€ PeerJ (biomedical) prompt templates â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_PEERJ_TASK1_REASONING = """\
You are a biomedical statistician verifying a clinical or statistical claim \
against the visual evidence.

Evidence type: {evi_type}
Domain: Biomedical (PeerJ)
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Image]
{kg_text}
{verifier_guidance}

Verification steps:
1. Decompose the claim into specific verifiable sub-claims \
(p-values, confidence intervals, sample sizes, demographic values, percentages, medians).
2. For each sub-claim, locate the exact value in the structured evidence above \
or directly in the image.
3. Verify whether each reported value matches the evidence exactly.
4. Aggregate: all sub-claims match -> Supported; any mismatch -> Refuted.

Use at most 3 short reasoning sentences before the final answer.
End your response with EXACTLY these two lines (choose one label):
LABEL: Supported
or
LABEL: Refuted
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

_PEERJ_TASK2_REASONING = """\
You are a biomedical statistician. Two pieces of visual evidence are shown. \
The first image is evidence_id_1 and the second is evidence_id_2. \
Identify which one exactly and completely supports the clinical or statistical \
claim. The other evidence may be related, partially matching, incomplete, or \
contradictory; do not choose it unless it satisfies every critical part of the claim.

Evidence type: {evi_type}
Domain: Biomedical (PeerJ)
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Images]
{kg_text}
{verifier_guidance}

Verification steps:
1. Decompose the claim into specific verifiable sub-claims \
(p-values, sample sizes, demographic values, medians, percentages).
2. Check evidence_id_1: do the values in the structured data exactly satisfy \
every critical sub-claim?
3. Check evidence_id_2: do the values in the structured data exactly satisfy \
every critical sub-claim?
4. Select the evidence that fully satisfies the claim, and reject the evidence \
that is incomplete, mismatched, reversed, or only partially related.

Use at most 3 short reasoning sentences before the final answer.
End your response with EXACTLY these two lines (choose one label):
LABEL: evidence_id_1
or
LABEL: evidence_id_2
CONFIDENCE: <a decimal between 0.0 and 1.0>"""


# â”€â”€ Standard (ML/NLP) prompt templates â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_TASK1_REASONING = """\
You are a scientific fact-checker. Examine the visual evidence and structured \
data carefully to verify the claim.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Image]
{kg_text}
{verifier_guidance}

Verification steps:
1. Decompose the claim into specific verifiable sub-claims \
(comparisons, exact values, trends, rankings).
2. For each sub-claim, locate the corresponding evidence in the structured \
data above or directly in the image.
3. State whether each sub-claim is Supported or Contradicted by the evidence.
4. Aggregate: if all critical sub-claims are supported -> Supported; \
if any critical sub-claim fails -> Refuted.

Use at most 3 short reasoning sentences before the final answer.
End your response with EXACTLY these two lines (choose one label):
LABEL: Supported
or
LABEL: Refuted
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

_TASK2_REASONING = """\
You are a scientific analyst. Two pieces of visual evidence are shown. \
The first image is evidence_id_1 and the second is evidence_id_2. \
Identify which one exactly and completely supports the claim. The other \
evidence may be related, partially matching, incomplete, or contradictory; do \
not choose it unless it satisfies every critical part of the claim.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Images]
{kg_text}{diff_block}
{verifier_guidance}

Verification steps:
1. Decompose the claim into specific verifiable sub-claims.
2. Check evidence_id_1: does the structured data and image exactly satisfy \
every critical sub-claim?
3. Check evidence_id_2: does the structured data and image exactly satisfy \
every critical sub-claim?
4. Select the evidence that fully satisfies the claim, and reject the evidence \
that is incomplete, mismatched, reversed, or only partially related.

Use at most 3 short reasoning sentences before the final answer.
End your response with EXACTLY these two lines (choose one label):
LABEL: evidence_id_1
or
LABEL: evidence_id_2
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

# Step 2: three perspective prompts â€” same full context as Step 1,
# different role focus, brief free-form reasoning (max 2 sentences).

_TASK1_CONSISTENCY_SKEPTIC = """\
You are a skeptical scientific reviewer. The visual evidence may have been \
subtly manipulated (e.g. swapped legend labels, flipped axes, changed cell \
values). Verify the claim with this in mind.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Image]
{kg_text}

Use at most 3 short reasoning sentences before the final answer.

End your response with EXACTLY these two lines (choose one label):
LABEL: Supported
or
LABEL: Refuted
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

_TASK1_CONSISTENCY_STANDARD = """\
You are a scientific fact-checker. Examine the visual evidence and structured \
data carefully to verify the claim.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Image]
{kg_text}

Use at most 3 short reasoning sentences before the final answer.

End your response with EXACTLY these two lines (choose one label):
LABEL: Supported
or
LABEL: Refuted
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

_TASK1_CONSISTENCY_NUMERIST = """\
You are a precise numerical analyst. Focus on whether each number, comparison \
direction, ranking, or trend in the claim exactly matches the evidence.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Image]
{kg_text}

Use at most 3 short reasoning sentences before the final answer.

End your response with EXACTLY these two lines (choose one label):
LABEL: Supported
or
LABEL: Refuted
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

# Task 2 perspective prompts (same pattern)
_TASK2_CONSISTENCY_SKEPTIC = """\
You are a skeptical scientific reviewer. The visual evidence may have been \
subtly manipulated. Verify which of the two items exactly and completely \
supports the claim, and reject the item that is incomplete, reversed, or only \
partially related.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Images]
{kg_text}{diff_block}

Use at most 3 short reasoning sentences before the final answer.

End your response with EXACTLY these two lines (choose one label):
LABEL: evidence_id_1
or
LABEL: evidence_id_2
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

_TASK2_CONSISTENCY_STANDARD = """\
You are a scientific analyst. Two pieces of visual evidence are shown. \
The first image is evidence_id_1 and the second is evidence_id_2. \
Identify which one exactly and completely supports the claim, not merely which \
one is more related.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Images]
{kg_text}{diff_block}

Use at most 3 short reasoning sentences before the final answer.

End your response with EXACTLY these two lines (choose one label):
LABEL: evidence_id_1
or
LABEL: evidence_id_2
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

_TASK2_CONSISTENCY_NUMERIST = """\
You are a precise numerical analyst. Two pieces of visual evidence are shown. \
The first image is evidence_id_1 and the second is evidence_id_2. Identify \
which one matches every critical number, comparison direction, ranking, trend, \
and scope in the claim most exactly.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Images]
{kg_text}{diff_block}

Use at most 3 short reasoning sentences before the final answer.

End your response with EXACTLY these two lines (choose one label):
LABEL: evidence_id_1
or
LABEL: evidence_id_2
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

# Fix 2: Critic prompts now include the structured KG evidence
_TASK1_CRITIC = """\
You are a rigorous scientific reviewer. Check the following claim \
verification for errors.

Claim: "{claim}"
Caption: "{caption}"

[Structured Evidence]
{kg_text}

Initial conclusion: {initial_label}
Majority vote from multiple independent runs: {majority_label}
Initial reasoning:
{initial_reasoning}

Re-examine the structured evidence and visual evidence as a devil's advocate:
- Do the values in the structured evidence contradict the initial conclusion?
- Was anything misread or overlooked in the numbers, trends, or comparisons?
- If the initial conclusion and majority vote disagree, explain which is \
more likely correct and why.

Use at most 3 short reasoning sentences internally, then respond with ONLY this JSON (no prose, no markdown):
{{
  "issues": ["<describe any specific errors found, empty list if none>"],
  "confidence_adjustment": <float -0.4 to 0.1, negative if initial label \
may be wrong, 0.0 if correct>
}}"""

_TASK2_CRITIC = """\
You are a rigorous scientific reviewer. Check the following evidence \
selection for errors.

Claim: "{claim}"
Caption: "{caption}"

[Structured Evidence]
{kg_text}

Initial conclusion: {initial_label}
Majority vote from multiple independent runs: {majority_label}
Initial reasoning:
{initial_reasoning}

Re-examine the structured evidence and both images as a devil's advocate:
- Does the structured evidence for the other piece actually fit the claim better?
- Was the comparison between the two evidence items thorough enough?
- If the initial conclusion and majority vote disagree, explain which is \
more likely correct and why.

Use at most 3 short reasoning sentences internally, then respond with ONLY this JSON (no prose, no markdown):
{{
  "issues": ["<describe any specific errors found, empty list if none>"],
  "confidence_adjustment": <float -0.4 to 0.1, negative if initial label \
may be wrong, 0.0 if correct>
}}"""

_TASK1_CORRECTION = """\
You are a scientific fact-checker. Your previous analysis needs to be \
reconsidered.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Image]
{kg_text}

Your previous conclusion was: {initial_label}
Majority vote from multiple independent runs: {majority_label}

A reviewer identified these issues with the previous analysis:
{issues}

Re-examine the visual evidence and structured data carefully, taking the \
above issues into account. Provide a fresh analysis and your final answer.

Verification steps:
1. Decompose the claim into specific verifiable sub-claims.
2. For each sub-claim, find the corresponding evidence in the structured \
data or image.
3. Considering the issues raised, do the observations match or contradict \
the claim?

Use at most 3 short reasoning sentences before the final answer.
End your response with EXACTLY these two lines (choose one label):
LABEL: Supported
or
LABEL: Refuted
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

_TASK2_CORRECTION = """\
You are a scientific fact-checker for a two-evidence selection task. Your \
previous analysis needs to be reconsidered.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Images]
{kg_text}

Your previous conclusion was: {initial_label}
Majority vote from multiple independent runs: {majority_label}

A reviewer identified these issues with the previous analysis:
{issues}

Re-examine both images and structured data carefully, taking the issues \
into account. The first image is evidence_id_1, the second is evidence_id_2. \
Provide a fresh analysis and your final answer.

Verification steps:
1. Decompose the claim into specific verifiable sub-claims.
2. For each sub-claim, find the corresponding evidence in evidence_id_1's \
structured data or image. State whether it is supported, contradicted, missing, \
or unclear.
3. For each sub-claim, find the corresponding evidence in evidence_id_2's \
structured data or image. State whether it is supported, contradicted, missing, \
or unclear.
4. Aggregate separately for each evidence item: the correct answer is the \
evidence that exactly and completely supports all critical sub-claims.
5. Reject evidence that is incomplete, mismatched, reversed, missing the key \
comparison/value/trend, or only partially related. Do not choose an evidence \
just because it is more relevant; choose the one that fully supports the claim.

Use at most 3 short reasoning sentences before the final answer.
End your response with EXACTLY these two lines (choose one label):
LABEL: evidence_id_1
or
LABEL: evidence_id_2
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

_TASK1_STRICT_RETRY = """\
Your previous response did not include a parseable final label. Re-evaluate \
the sample from scratch.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Image]
{kg_text}

Write IMPORTANT_REASONING first in at most 5 short sentences. Put the most \
important evidence point at the beginning. Then write FINAL_PREDICTION exactly \
as shown below. Do not write any text after CONFIDENCE. Do not use labels \
other than Supported or Refuted.

IMPORTANT_REASONING:
1. <most important evidence point>

FINAL_PREDICTION:
LABEL: <Supported or Refuted>
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

_TASK2_STRICT_RETRY = """\
Your previous response did not include a parseable final label. Re-evaluate \
the sample from scratch.

Evidence type: {evi_type}
Domain: {domain}
Claim: "{claim}"
Caption: "{caption}"{context_block}{negation_block}

[Structured Evidence Extracted from Images]
{kg_text}{diff_block}

Write IMPORTANT_REASONING first in at most 5 short sentences. Put the most \
important direct comparison between evidence_id_1 and evidence_id_2 at the \
beginning. Then write FINAL_PREDICTION exactly as shown below. Do not write \
any text after CONFIDENCE. Do not use labels other than evidence_id_1 or \
evidence_id_2.

IMPORTANT_REASONING:
1. <most important evidence comparison>

FINAL_PREDICTION:
LABEL: <evidence_id_1 or evidence_id_2>
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

_TASK1_LABEL_ONLY_RETRY = """\
The previous attempts failed to produce a parseable final label.
Use the claim, caption, context, structured evidence, and image above to choose \
exactly one Task 1 label.

Rules:
- Do not output reasoning.
- Do not output "unclear", "unknown", "both", or "cannot determine".
- Do not use labels other than Supported or Refuted.
- Output exactly two lines and nothing else.

LABEL: <Supported or Refuted>
CONFIDENCE: <a decimal between 0.0 and 1.0>"""

_TASK2_LABEL_ONLY_RETRY = """\
The previous attempts failed to produce a parseable final label.
Use the claim, caption, context, structured evidence, and both images above to \
choose exactly one Task 2 evidence label.

Rules:
- The first image is evidence_id_1.
- The second image is evidence_id_2.
- Do not explain an already chosen label. Make a fresh, short two-sided evidence check.
- Do not output "unclear", "unknown", "both", "neither", or "cannot determine".
- Do not use labels other than evidence_id_1 or evidence_id_2.
- Keep each evidence check to one short sentence.
- Output exactly this format and nothing else.

CLAIM_CRITICAL_POINT: <one sentence naming the decisive claim requirement>
EVIDENCE_ID_1_CHECK: MATCH/FAIL/UNCLEAR - <one short evidence point>
EVIDENCE_ID_2_CHECK: MATCH/FAIL/UNCLEAR - <one short evidence point>
LABEL: <evidence_id_1 or evidence_id_2>
CONFIDENCE: <a decimal between 0.0 and 1.0>"""


# â”€â”€ Prompt builders â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

import re as _re

# KG text injected into Verifier prompts: cap to avoid exceeding the model's
# 8192-token context window (prompt + max_tokens must fit within that budget).
_MAX_KG_CHARS = 4_000


def _truncate_kg(kg_text: str) -> str:
    if not kg_text or len(kg_text) <= _MAX_KG_CHARS:
        return kg_text
    return kg_text[:_MAX_KG_CHARS] + "\n... [truncated]"


def _extract_task2_diff(kg_text: str) -> str:
    """Parse per-evidence values and observations from Task 2 KG and build a diff block.

    Fixes applied:
      Issue 2: Tolerant split pattern handles minor KG format variations
               (e.g., single vs double dashes, underscores vs spaces).
      Issue 3: KEY_OBSERVATIONS uses greedy (.*) match to end of section --
               avoids early termination on metric tokens like "AUROC:" or
               "SCORE:" that appear as natural text inside observations.
      Issue 1: Also extracts RELEVANT_VALUES / RELEVANT_DATAPOINTS so the
               comparison block includes raw numeric grounding, not just
               LLM-generated summary text.
      Issue 4: Improved multi-line output format for clearer LLM comparison.
    """
    obs1 = obs2 = ""
    vals1 = vals2 = ""

    # Issue 2 fix: tolerant split -- handles "--- EVIDENCE_ID_1 ---",
    # "-- EVIDENCE_ID_1 --", "### EVIDENCE_ID_1 ###", etc.
    parts = _re.split(r"---?\s*EVIDENCE_?ID_?([12])\s*---?", kg_text, flags=_re.I)
    # parts: ['prefix', '1', '<ev1 content>', '2', '<ev2 content>', ...]

    for i in range(1, len(parts) - 1, 2):
        ev_id = parts[i].strip()
        content = parts[i + 1] if i + 1 < len(parts) else ""

        # Issue 1 fix: extract raw numeric values for grounding.
        # RELEVANT_VALUES (tables) and RELEVANT_DATAPOINTS (figures) are always
        # followed by BOLD_CELLS or KEY_OBSERVATIONS, so these boundaries are safe.
        val_match = _re.search(
            r"RELEVANT(?:_VALUES|_DATAPOINTS):(.*?)"
            r"(?=\n(?:BOLD_CELLS|KEY_OBSERVATIONS)\s*:|\Z)",
            content, _re.I | _re.DOTALL,
        )
        if val_match:
            vals = val_match.group(1).strip()
            if ev_id == "1":
                vals1 = vals
            else:
                vals2 = vals

        # Issue 3 fix: KEY_OBSERVATIONS is always the last field in each evidence
        # section. Match greedily to end of content so that metric-like tokens
        # inside observation text (e.g. "AUROC: 0.85") do NOT cause early cut-off.
        obs_match = _re.search(r"KEY_OBSERVATIONS:(.*)", content, _re.I | _re.DOTALL)
        if obs_match:
            obs = obs_match.group(1).strip()
            if ev_id == "1":
                obs1 = obs
            else:
                obs2 = obs

    if not obs1 and not obs2 and not vals1 and not vals2:
        return ""

    # Issue 4 fix: clearer multi-line format with explicit section headers
    # so the LLM can reason comparatively rather than independently.
    lines = ["\n\n[Evidence Comparison]"]
    if obs1 or vals1:
        lines.append("\nEvidence 1 key data:")
        if vals1:
            lines.append(vals1)
        if obs1:
            lines.append(f"Observations: {obs1}")
    if obs2 or vals2:
        lines.append("\nEvidence 2 key data:")
        if vals2:
            lines.append(vals2)
        if obs2:
            lines.append(f"Observations: {obs2}")
    return "\n".join(lines)


def _swap_task2_kg_sections(kg_text: str) -> str:
    """Swap EVIDENCE_ID_1 and EVIDENCE_ID_2 sections for Task 2 order tests.

    The swapped-image debiasing pass shows image 2 first and image 1 second.
    Its structured evidence text must be swapped as well; otherwise the prompt
    presents image order and KG labels that disagree.
    """
    if not kg_text:
        return kg_text
    parts = _re.split(r"---?\s*EVIDENCE_?ID_?([12])\s*---?", kg_text, flags=_re.I)
    sections: dict[str, str] = {}
    prefix = parts[0] if parts else ""
    for i in range(1, len(parts) - 1, 2):
        ev_id = parts[i].strip()
        sections[ev_id] = parts[i + 1]
    if "1" not in sections or "2" not in sections:
        return kg_text
    return (
        prefix
        + "--- EVIDENCE_ID_1 ---"
        + sections["2"].rstrip()
        + "\n\n--- EVIDENCE_ID_2 ---"
        + sections["1"].rstrip()
    )


_SYMBOLIC_CAUTION_GUIDANCE = """

[Symbolic Verification Guidance]
The symbolic block, if present, is an auxiliary numeric calculation. Do not
treat SYMBOLIC_VERDICT as a hard final label. First verify that RELIABILITY is
high and that USED_VALUES match the row, column, unit, and metric required by
the claim. If the symbolic block is medium/low reliability, uncertain, or not
aligned with the structured evidence/image, rely on the visual/table evidence
instead.
"""

_SYMMETRIC_FACT_CHECK_GUIDANCE = """

[Balanced Factual Check]
Evaluate support and contradiction symmetrically:
- Supported requires every critical part of the claim to be directly supported
  by the evidence.
- Refuted requires at least one critical part to be directly contradicted by
  the evidence.
- Do not invent a contradiction. If evidence is incomplete or ambiguous, do not
  switch to Refuted only because a possible weakness can be imagined.
"""

_COMPARISON_DECOMPOSITION_GUIDANCE = """

[Comparison Decomposition Checklist]
This is a comparison claim. Before assigning the label, explicitly identify:
- Subject: the method/model/group/entity whose performance is claimed.
- Comparator: the method/model/group/entity it is compared against.
- Metric: the exact score, resource, error, rate, or outcome being compared.
- Direction: whether the claim requires higher, lower, better, worse, increase,
  decrease, best, worst, more, or less.
- Scope: whether the claim applies to all settings, most settings, one dataset,
  one panel, one row/column, or a specific condition.

Then verify the evidence against that checklist:
1. Locate the subject and comparator in the structured evidence or image.
2. Check the metric direction, including whether higher or lower is better.
3. Check every scope item required by words such as all, consistently, across,
   overall, best, or only.
4. Label Supported only if every critical comparison requirement is directly
   supported. If any required comparison direction or scope item fails, label
   Refuted.
"""

_TREND_VERIFICATION_GUIDANCE = """

[Trend Verification Checklist]
This is a trend claim. Before assigning the label, explicitly identify:
- Variable being varied: x-axis, time, stage, category order, row/column order,
  dose, threshold, group, or condition.
- Measured quantity: y-axis, metric, rate, score, risk, correlation, error, or
  count whose trend is claimed.
- Required direction: increase, decrease, decline, rise, fall, stable, peak,
  U-shape, monotonic, analogous trend, or no trend.
- Scope: whether the trend must hold for every entity/model/group, the overall
  average, a named panel, a subset, or only one example.

Then verify the evidence against that checklist:
1. Read the ordered values or visual direction in the required scope.
2. Check whether the direction holds across the whole claimed range, not just
   one adjacent pair, unless the claim names only one local comparison.
3. For "gradually", "consistently", "monotonic", "each", or "all", any
   counterexample in the required scope refutes the claim.
4. For "analogous/similar trend", compare the shape and direction, not only
   whether both series change somewhere.
5. Label Supported only if the claimed trend direction and scope are directly
   supported. If a required direction, ordering, or scope item fails, label
   Refuted.
"""

_VISUAL_MAPPING_VERIFICATION_GUIDANCE = """

[Visual Mapping Verification]
The structured evidence includes claim-critical visual mapping fields. Before
assigning the final label:
- Check CLAIM_TARGET first: use the named panel/subfigure, chart type, entities,
  metric/axis, and required relation. Do not verify the claim against a
  different panel, metric, group, or scope.
- Bind each claim entity to the mapped visual element (legend color/line/marker,
  bar group, category position, or panel content).
- Verify TARGET_VISUAL_READINGS and CLAIM_CRITICAL_READINGS: exact/approximate
  values, sign, ranking, trend, comparison direction, and significance markers
  must match the claim-critical requirement.
- Do not rely on legend order, caption wording, or image position if the visual
  mapping contradicts them.
- If CLAIM_TARGET, CLAIM_ENTITY_BINDINGS, TARGET_VISUAL_READINGS, or
  UNCLEAR_MAPPING show that a critical entity, panel, metric, sign, direction,
  or significance marker is unclear, re-check the original image and do not
  treat unsupported assumptions as evidence.
"""

_FIGURE_SUBTYPE_VERIFICATION_GUIDANCE = """

[Figure Subtype Verification]
If the evidence is one of these figure types, apply the matching checks before
the final label. These are soft checks, not automatic rules:
- Multi-panel figure: verify the exact panel/subfigure/side named or implied by
  the claim; do not aggregate evidence from unrelated panels.
- Heatmap/correlation plot: bind the exact row and column entities, confirm
  color legend direction, positive/negative sign, and significance markers.
- Confusion matrix: determine actual vs predicted axes, then verify the target
  class row/column and whether the percentage is correct classification or
  misclassification.
- Line plot: bind the target curve by legend/color/marker and verify the
  claimed x-axis interval, not only the global trend.
- Bar/ranking plot: verify category order, legend/group mapping, metric
  polarity, and highest/lowest/ranking claims on the correct metric.
- Box/scatter plot: verify group mapping, axis variable, center/distribution or
  point pattern, and any significance annotation required by the claim.
If the subtype-specific target cannot be located clearly, mark that part as
unclear rather than assuming it supports the claim.
"""

_DISTILLED_CONTEXT_GUIDANCE = """

[Context Use Caution]
The context is neutral interpretation and evidence-location support only. Use
it for definitions, experimental settings, metric direction, entity aliases,
and referenced table/figure/panel captions. The final label must be grounded in
the provided structured evidence and visible table/figure content.

If the context contains a "Do not use as evidence" field, treat those statements
as non-evidence. Do not use author conclusions, paper prose, or retrieved text
such as "results show", "outperforms", "is associated with", or "significantly
improves" as proof of Supported or Refuted unless the visual/table evidence
itself confirms the same claim-critical facts.
"""


def _build_verifier_guidance(config, kg_text: str, plan=None) -> str:
    mode = getattr(config, "verifier_mode", "standard") if config else "standard"
    blocks = []
    if (
        plan
        and getattr(plan, "parse_strategy", "") == "figure"
        and getattr(plan, "focus_type", "") in {"comparison", "metric_value", "numeric_fact", "ranking", "trend"}
        and "VISUAL_MAPPING:" in (kg_text or "")
    ):
        blocks.append(_VISUAL_MAPPING_VERIFICATION_GUIDANCE)
        blocks.append(_FIGURE_SUBTYPE_VERIFICATION_GUIDANCE)
    if mode in {"symbolic_cautious", "symmetric"} and "[Symbolic Verification]" in (kg_text or ""):
        blocks.append(_SYMBOLIC_CAUTION_GUIDANCE)
    if mode == "symmetric":
        blocks.append(_SYMMETRIC_FACT_CHECK_GUIDANCE)
    if plan and plan.focus_type == "comparison":
        blocks.append(_COMPARISON_DECOMPOSITION_GUIDANCE)
    if plan and plan.focus_type == "trend":
        blocks.append(_TREND_VERIFICATION_GUIDANCE)
    return "".join(blocks)


def _fallback_label_from_structured_evidence(kg_text: str, valid_labels: List[str], task: int) -> str | None:
    if task != 1 or "Refuted" not in valid_labels:
        return None
    text = (kg_text or "").lower()
    refute_cues = (
        "contradict",
        "contradicts",
        "contradicted",
        "contradictory",
        "rather than",
        "instead of",
        "does not support",
        "not supported",
        "mismatch",
        "opposite",
    )
    if any(cue in text for cue in refute_cues):
        return "Refuted"
    return None


def _build_reasoning_prompt(
    sample: dict, task: int, kg_text: str, context_text: str, plan=None,
    config=None, discrepancy_text: str = "",
) -> str:
    context_block   = f"\n\n[Context]\n{context_text}" if context_text else ""
    if task == 2 and discrepancy_text:
        context_block += _DISCREPANCY_CAUTION.format(discrepancy_text=discrepancy_text)
    negation_block  = _NEGATION_WARNING if (plan and plan.has_negation) else ""
    domain          = DOMAIN_NAMES.get(sample.get("domain", ""), sample.get("domain", "Unknown"))
    evi_type        = sample.get("evi_type", "figure")
    is_peerj        = sample.get("domain", "").lower() == "peerj"

    if is_peerj:
        template = _PEERJ_TASK1_REASONING if task == 1 else _PEERJ_TASK2_REASONING
    else:
        template = _TASK1_REASONING if task == 1 else _TASK2_REASONING

    kwargs = dict(
        evi_type=evi_type,
        domain=domain,
        claim=sample["claim"],
        caption=sample.get("caption", ""),
        context_block=context_block,
        negation_block=negation_block,
        kg_text=_truncate_kg(kg_text) or "(no structured extraction available)",
        verifier_guidance=(
            _build_verifier_guidance(config, kg_text, plan)
            + (
                _DISTILLED_CONTEXT_GUIDANCE
                if "[Distilled neutral context]" in (context_text or "")
                else ""
            )
        ),
    )
    if task == 2:
        kwargs["diff_block"] = _extract_task2_diff(kg_text)
    return template.format(**kwargs)


def _build_strict_retry_prompt(
    sample: dict, task: int, kg_text: str, context_text: str, plan=None,
    discrepancy_text: str = "",
) -> str:
    context_block  = f"\n\n[Context]\n{context_text}" if context_text else ""
    if task == 2 and discrepancy_text:
        context_block += _DISCREPANCY_CAUTION.format(discrepancy_text=discrepancy_text)
    negation_block = _NEGATION_WARNING if (plan and plan.has_negation) else ""
    domain         = DOMAIN_NAMES.get(sample.get("domain", ""), sample.get("domain", "Unknown"))
    evi_type       = sample.get("evi_type", "figure")
    template       = _TASK1_STRICT_RETRY if task == 1 else _TASK2_STRICT_RETRY
    kwargs = dict(
        evi_type=evi_type,
        domain=domain,
        claim=sample["claim"],
        caption=sample.get("caption", ""),
        context_block=context_block,
        negation_block=negation_block,
        kg_text=_truncate_kg(kg_text) or "(no structured extraction available)",
    )
    if task == 2:
        kwargs["diff_block"] = _extract_task2_diff(kg_text)
    return template.format(**kwargs)


def _build_label_only_retry_prompt(
    sample: dict, task: int, kg_text: str, context_text: str, plan=None,
    discrepancy_text: str = "",
) -> str:
    context_block  = f"\n\n[Context]\n{context_text}" if context_text else ""
    if task == 2 and discrepancy_text:
        context_block += _DISCREPANCY_CAUTION.format(discrepancy_text=discrepancy_text)
    negation_block = _NEGATION_WARNING if (plan and plan.has_negation) else ""
    domain         = DOMAIN_NAMES.get(sample.get("domain", ""), sample.get("domain", "Unknown"))
    evi_type       = sample.get("evi_type", "figure")
    template       = _TASK1_LABEL_ONLY_RETRY if task == 1 else _TASK2_LABEL_ONLY_RETRY
    prompt = (
        f"Evidence type: {evi_type}\n"
        f"Domain: {domain}\n"
        f"Claim: \"{sample['claim']}\"\n"
        f"Caption: \"{sample.get('caption', '')}\""
        f"{context_block}{negation_block}\n\n"
        f"[Structured Evidence]\n"
        f"{_truncate_kg(kg_text) or '(no structured extraction available)'}"
    )
    if task == 2:
        prompt += _extract_task2_diff(kg_text)
    return prompt + "\n\n" + template


def _retry_task2_label(
    backend: "VLMBackend",
    sample: dict,
    image_paths: List[str],
    kg_text: str,
    context_text: str,
    plan: "Plan",
    config: "AgentConfig",
    valid_labels: List[str],
    discrepancy_text: str = "",
) -> tuple[str | None, str | None, str | None]:
    """Task 2-only label retry: thinking strict retry, then no-thinking fallback."""
    retry_response = None
    label_only_response = None

    retry_prompt = _build_strict_retry_prompt(
        sample, 2, kg_text, context_text, plan, discrepancy_text=discrepancy_text
    )
    retry_messages = backend.build_messages(retry_prompt, image_paths)
    retry_response = backend.chat(
        retry_messages,
        temperature=0.1,
        max_tokens=config.max_tokens,
        n=1,
    )[0]
    parsed_label = extract_label_or_none(retry_response, valid_labels)
    if parsed_label is not None:
        return parsed_label, retry_response, label_only_response

    label_only_prompt = _build_label_only_retry_prompt(
        sample, 2, kg_text, context_text, plan, discrepancy_text=discrepancy_text
    )
    label_only_messages = backend.build_messages(label_only_prompt, image_paths)
    label_only_response = backend.chat(
        label_only_messages,
        temperature=0.0,
        max_tokens=512,
        n=1,
        enable_thinking=False,
    )[0]
    parsed_label = extract_label_or_none(label_only_response, valid_labels)
    return parsed_label, retry_response, label_only_response


def _build_task2_position_tiebreaker_prompt(
    sample: dict,
    kg_text: str,
    context_text: str,
    plan: "Plan",
    config: "AgentConfig",
    original_label: str,
    swapped_label: str,
    discrepancy_text: str = "",
) -> str:
    context_block = f"\n\n[Context]\n{context_text}" if context_text else ""
    if discrepancy_text:
        context_block += _DISCREPANCY_CAUTION.format(discrepancy_text=discrepancy_text)
    negation_block = _NEGATION_WARNING if (plan and plan.has_negation) else ""
    domain = DOMAIN_NAMES.get(sample.get("domain", ""), sample.get("domain", "Unknown"))
    evi_type = sample.get("evi_type", "figure")
    return _TASK2_POSITION_TIEBREAKER.format(
        evi_type=evi_type,
        domain=domain,
        claim=sample["claim"],
        caption=sample.get("caption", ""),
        context_block=context_block,
        negation_block=negation_block,
        kg_text=_truncate_kg(kg_text) or "(no structured extraction available)",
        diff_block=_extract_task2_diff(kg_text),
        original_label=original_label,
        swapped_label=swapped_label,
    )


def _extract_task2_tiebreaker_decision(
    text: str,
    valid_labels: List[str],
) -> tuple[str | None, float | None, str | None, str]:
    text = text or ""
    status = _re.search(r"(?im)^\s*DECISION_STATUS\s*:\s*(decisive|uncertain)\s*$", text)
    if not status:
        return None, None, None, "missing_decision_status"
    status_value = status.group(1).lower()
    if status_value != "decisive":
        return None, None, status_value, "decision_status_uncertain"

    if not _re.search(r"(?im)^\s*REQUIREMENT_CHECKS\s*:", text):
        return None, None, status_value, "missing_requirement_checks"

    evidence_1_checks = _re.findall(
        r"(?im)^\s*-\s*evidence_id_1\s*:\s*(MATCH|FAIL|UNCLEAR)\b",
        text,
    )
    evidence_2_checks = _re.findall(
        r"(?im)^\s*-\s*evidence_id_2\s*:\s*(MATCH|FAIL|UNCLEAR)\b",
        text,
    )
    if not evidence_1_checks or not evidence_2_checks:
        return None, None, status_value, "missing_two_sided_requirement_checks"

    if not _re.search(
        r"(?im)^\s*EVIDENCE_ID_1_SUMMARY\s*:\s*(all_match|partial_match|critical_fail)\s*$",
        text,
    ):
        return None, None, status_value, "missing_evidence_id_1_summary"
    if not _re.search(
        r"(?im)^\s*EVIDENCE_ID_2_SUMMARY\s*:\s*(all_match|partial_match|critical_fail)\s*$",
        text,
    ):
        return None, None, status_value, "missing_evidence_id_2_summary"

    label = None
    for pattern in (
        r"(?im)^\s*FINAL_LABEL\s*:\s*(evidence_id_[12])\s*$",
        r"(?im)^\s*LABEL\s*:\s*(evidence_id_[12])\s*$",
    ):
        m = _re.search(pattern, text)
        if m:
            value = m.group(1).strip()
            for label in valid_labels:
                if label.lower() == value.lower():
                    conf = extract_verbal_confidence(text)
                    return label, conf, status_value, "accepted"
    return None, None, status_value, "missing_final_label"


def _extract_task2_tiebreaker_label(text: str, valid_labels: List[str]) -> str | None:
    label, _, _, _ = _extract_task2_tiebreaker_decision(text, valid_labels)
    return label


def _run_task2_position_tiebreaker(
    backend: "VLMBackend",
    sample: dict,
    image_paths: List[str],
    kg_text: str,
    context_text: str,
    plan: "Plan",
    config: "AgentConfig",
    valid_labels: List[str],
    original_label: str,
    swapped_label: str,
    discrepancy_text: str = "",
) -> tuple[str | None, float | None, str | None, str | None, str]:
    prompt = _build_task2_position_tiebreaker_prompt(
        sample,
        kg_text,
        context_text,
        plan,
        config,
        original_label,
        swapped_label,
        discrepancy_text=discrepancy_text,
    )
    messages = backend.build_messages(prompt, image_paths)
    response = backend.chat(
        messages,
        temperature=0.0,
        max_tokens=getattr(config, "task2_tiebreaker_max_tokens", config.max_tokens),
        n=1,
        enable_thinking=False,
    )[0]
    label, conf, status, reason = _extract_task2_tiebreaker_decision(response, valid_labels)
    return label, conf, response, status, reason


_MAX_REASONING_FOR_CRITIC = 400  # Fix 4: truncate long Step 1 reasoning


def _build_consistency_prompts(
    sample: dict, task: int, kg_text: str, context_text: str, plan=None,
    discrepancy_text: str = "",
) -> list:
    """Return 3 filled prompt strings (same structure as Step 1) for Step 2."""
    if task == 1:
        templates = [
            _TASK1_CONSISTENCY_SKEPTIC,
            _TASK1_CONSISTENCY_STANDARD,
            _TASK1_CONSISTENCY_NUMERIST,
        ]
    else:
        templates = [
            _TASK2_CONSISTENCY_SKEPTIC,
            _TASK2_CONSISTENCY_STANDARD,
            _TASK2_CONSISTENCY_NUMERIST,
        ]

    context_block  = f"\n\n[Context]\n{context_text}" if context_text else ""
    if task == 2 and discrepancy_text:
        context_block += _DISCREPANCY_CAUTION.format(discrepancy_text=discrepancy_text)
    negation_block = _NEGATION_WARNING if (plan and plan.has_negation) else ""
    domain         = DOMAIN_NAMES.get(sample.get("domain", ""), sample.get("domain", "Unknown"))
    evi_type       = sample.get("evi_type", "figure")
    kg             = _truncate_kg(kg_text) or "(no structured extraction available)"

    kwargs = dict(
        evi_type=evi_type,
        domain=domain,
        claim=sample["claim"],
        caption=sample.get("caption", ""),
        context_block=context_block,
        negation_block=negation_block,
        kg_text=kg,
    )
    if task == 2:
        kwargs["diff_block"] = _extract_task2_diff(kg_text)

    return [tmpl.format(**kwargs) for tmpl in templates]


def _build_critic_prompt(
    sample: dict, initial_label: str, initial_reasoning: str,
    majority_label: str, task: int, kg_text: str,
) -> str:
    # Fix 4: truncate reasoning to avoid oversized Critic prompt
    if len(initial_reasoning) > _MAX_REASONING_FOR_CRITIC:
        initial_reasoning = initial_reasoning[:_MAX_REASONING_FOR_CRITIC] + "..."

    template = _TASK1_CRITIC if task == 1 else _TASK2_CRITIC
    return template.format(
        claim=sample["claim"],
        caption=sample.get("caption", ""),
        kg_text=_truncate_kg(kg_text) or "(no structured extraction available)",
        initial_label=initial_label,
        majority_label=majority_label,
        initial_reasoning=initial_reasoning,
    )


def _build_correction_prompt(
    sample: dict, initial_label: str, majority_label: str,
    issues: List[str], task: int, kg_text: str, context_text: str, plan=None,
    discrepancy_text: str = "",
) -> str:
    context_block  = f"\n\n[Context]\n{context_text}" if context_text else ""
    if task == 2 and discrepancy_text:
        context_block += _DISCREPANCY_CAUTION.format(discrepancy_text=discrepancy_text)
    negation_block = _NEGATION_WARNING if (plan and plan.has_negation) else ""
    domain         = DOMAIN_NAMES.get(sample.get("domain", ""), sample.get("domain", "Unknown"))
    evi_type       = sample.get("evi_type", "figure")
    issues_text    = "\n".join(f"- {i}" for i in issues) if issues else "- No specific issues identified"
    template       = _TASK1_CORRECTION if task == 1 else _TASK2_CORRECTION
    return template.format(
        evi_type=evi_type,
        domain=domain,
        claim=sample["claim"],
        caption=sample.get("caption", ""),
        context_block=context_block,
        negation_block=negation_block,
        kg_text=_truncate_kg(kg_text) or "(no structured extraction available)",
        initial_label=initial_label,
        majority_label=majority_label,
        issues=issues_text,
    )


# â”€â”€ Verifier â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class Verifier:
    """
    Core reasoning module combining Steps 1-3 and self-correction.

    Steps:
      1. Initial reasoning with sub-claim decomposition (temp=0.1)
      2. Self-consistency: N samples at higher temp -> penalty if agreement<0.5
      3. Critic (only when plan.need_adversarial=True) -> confidence_adjustment
      Self-correction: triggered when confidence is low or labels disagree

    Returns: (label, final_confidence, breakdown_dict)
    """

    def verify(
        self,
        backend: "VLMBackend",
        sample: dict,
        image_paths: List[str],
        kg_text: str,
        context_text: str,
        plan: "Plan",
        config: "AgentConfig",
        valid_labels: List[str],
        task: int,
        discrepancy_text: str = "",
    ) -> Tuple[str, float, dict]:

        reasoning_prompt = _build_reasoning_prompt(
            sample,
            task,
            kg_text,
            context_text,
            plan,
            config,
            discrepancy_text=discrepancy_text,
        )
        messages = backend.build_messages(reasoning_prompt, image_paths)

        # â”€â”€ Step 1: initial reasoning â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        step1_parse_failed = False
        step1_unresolved = False
        step1_retry_used = False
        step1_retry_response = None
        step1_label_only_retry_used = False
        step1_label_only_response = None
        step1_fallback_label = None
        try:
            response = backend.chat(messages, temperature=0.1, max_tokens=config.max_tokens, n=1)[0]
            parsed_label = extract_label_or_none(response, valid_labels)
            if parsed_label is None:
                step1_parse_failed = True
                retry_prompt = _build_strict_retry_prompt(
                    sample,
                    task,
                    kg_text,
                    context_text,
                    plan,
                    discrepancy_text=discrepancy_text,
                )
                retry_messages = backend.build_messages(retry_prompt, image_paths)
                retry_resp = backend.chat(
                    retry_messages,
                    temperature=0.1,
                    max_tokens=config.max_tokens,
                    n=1,
                )[0]
                step1_retry_used = True
                step1_retry_response = retry_resp
                parsed_label = extract_label_or_none(retry_resp, valid_labels)

            if parsed_label is None:
                label_only_prompt = _build_label_only_retry_prompt(
                    sample,
                    task,
                    kg_text,
                    context_text,
                    plan,
                    discrepancy_text=discrepancy_text,
                )
                label_only_messages = backend.build_messages(label_only_prompt, image_paths)
                label_only_resp = backend.chat(
                    label_only_messages,
                    temperature=0.0,
                    max_tokens=512,
                    n=1,
                    enable_thinking=False,
                )[0]
                step1_label_only_retry_used = True
                step1_label_only_response = label_only_resp
                parsed_label = extract_label_or_none(label_only_resp, valid_labels)

            if parsed_label is None:
                step1_fallback_label = _fallback_label_from_structured_evidence(
                    kg_text, valid_labels, task
                )
                label_s1 = step1_fallback_label
                step1_unresolved = label_s1 is None
                if step1_unresolved:
                    # Temporary placeholder only. Downstream correction prompts must
                    # not treat this as a real previous conclusion.
                    label_s1 = valid_labels[0]
            else:
                label_s1 = parsed_label
            verbal_conf = extract_verbal_confidence(response)
        except Exception as exc:
            print(f"\n  [WARN] Verifier Step1: {exc}")
            default = valid_labels[0]
            return default, 0.5, {
                "step1_label": default, "verbal_conf": 0.5,
                "step2_majority_label": default, "step2_sampled_labels": [],
                "agreement": 1.0,
                "critic_adj": 0.0, "critic_issues": [], "pre_correction_conf": 0.5,
                "corrected": False, "corrected_label": None, "corrected_conf": None,
                "final_conf": 0.5,
            }

        # â”€â”€ Position-bias debiasing (Task 2 only) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # Run Step 1 a second time with the two images swapped.
        # If the swapped run picks the same physical image, the decision is
        # consistent regardless of position -> keep label_s1.
        # If they disagree, cap agreement after Step 2 and force correction.
        task2_swap_raw_label = None
        task2_swap_corrected_label = None
        task2_position_consistent = None
        task2_position_agreement = None
        task2_position_issue = None
        task2_swap_retry_response = None
        task2_swap_label_only_response = None
        task2_swapped_kg_used = False
        task2_tiebreaker_used = False
        task2_tiebreaker_label = None
        task2_tiebreaker_conf = None
        task2_tiebreaker_response = None
        task2_tiebreaker_status = None
        task2_tiebreaker_reject_reason = None
        if task == 2 and len(image_paths) == 2 and getattr(config, "debias_task2", True):
            try:
                swapped_paths   = [image_paths[1], image_paths[0]]
                swapped_kg_text = _swap_task2_kg_sections(kg_text)
                task2_swapped_kg_used = swapped_kg_text != kg_text
                swap_prompt     = _build_reasoning_prompt(sample, task, swapped_kg_text, context_text, plan, config)
                swap_messages   = backend.build_messages(swap_prompt, swapped_paths)
                swap_response   = backend.chat(swap_messages, temperature=0.1, max_tokens=config.max_tokens, n=1)[0]
                swap_raw_label  = extract_label_or_none(swap_response, valid_labels)
                if swap_raw_label is None:
                    swap_raw_label, task2_swap_retry_response, task2_swap_label_only_response = (
                        _retry_task2_label(
                            backend,
                            sample,
                            swapped_paths,
                            swapped_kg_text,
                            context_text,
                            plan,
                            config,
                            valid_labels,
                        )
                    )
                if swap_raw_label is None:
                    raise ValueError("swapped verifier response did not contain a valid label after retry")
                # Invert the label to restore the original image ordering:
                # "evidence_id_1" from swapped run -> the physical 1st image was img2 -> real answer is evidence_id_2
                _swap_map = {"evidence_id_1": "evidence_id_2", "evidence_id_2": "evidence_id_1"}
                swap_corrected_label = _swap_map.get(swap_raw_label, swap_raw_label)
                task2_swap_raw_label = swap_raw_label
                task2_swap_corrected_label = swap_corrected_label
                task2_position_consistent = swap_corrected_label == label_s1
                task2_position_agreement = 1.0 if task2_position_consistent else 0.0
                if not task2_position_consistent:
                    task2_position_issue = (
                        "Position-order inconsistency: original order selected "
                        f"{label_s1}, but swapped order maps back to {swap_corrected_label}."
                    )
                    print(f"\n  [INFO] Position bias detected: original={label_s1}, swapped={swap_corrected_label}")
            except Exception as exc:
                print(f"\n  [WARN] Verifier debiasing: {exc}")

        # â”€â”€ Step 2: self-consistency (3 perspectives at temp=0.1) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # Skipped for descriptive claims (same gate as Critic) to save time.
        # Qwen thinking models need the same token budget as Step 1; otherwise
        # the hidden reasoning can consume the whole budget before the LABEL line.
        majority_label = label_s1
        agreement = 1.0  # default: full agreement (used when skipped or failed)
        sampled_labels = []
        consistency_parse_failures = 0
        run_consistency = plan.focus_type != "descriptive"
        if run_consistency:
            try:
                consistency_prompts = _build_consistency_prompts(
                    sample,
                    task,
                    kg_text,
                    context_text,
                    plan,
                    discrepancy_text=discrepancy_text,
                )
                for prompt in consistency_prompts:
                    msgs = backend.build_messages(prompt, image_paths)
                    resp_c = backend.chat(msgs, temperature=0.1,
                                          max_tokens=config.max_tokens, n=1)[0]
                    parsed_c = extract_label_or_none(resp_c, valid_labels)
                    if parsed_c is None:
                        consistency_parse_failures += 1
                    else:
                        sampled_labels.append(parsed_c)
                if sampled_labels:
                    majority_label = max(set(sampled_labels), key=sampled_labels.count)
                    agreement = sum(1 for l in sampled_labels if l == label_s1) / len(sampled_labels)
                else:
                    agreement = 0.0
            except Exception as exc:
                print(f"\n  [WARN] Verifier Step2: {exc}")

        step1_label_original = None if step1_unresolved else label_s1  # preserve for breakdown
        self_agreement_before_position = agreement

        if task2_position_consistent is False:
            # Treat position disagreement as a strong consistency failure.
            # This mirrors Task 1's agreement-based scoring while using the
            # swapped-order check as an additional Task 2 consistency signal.
            agreement = min(agreement, 0.34)

        # â”€â”€ Step 3: critic (conditional on focus_type) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        run_critic = config.enable_critic and plan.need_adversarial

        critic_adj = 0.0
        issues: List[str] = []
        initial_label_for_review = label_s1
        initial_reasoning_for_review = response
        majority_label_for_review = majority_label
        if step1_unresolved:
            if sampled_labels:
                initial_label_for_review = majority_label
                initial_reasoning_for_review = (
                    "Initial verifier label was unavailable because prior attempts "
                    "failed to produce a parseable LABEL. Using the consistency "
                    "majority as the provisional conclusion."
                )
            else:
                initial_label_for_review = "unavailable"
                majority_label_for_review = "unavailable"
                initial_reasoning_for_review = (
                    "Initial verifier label was unavailable because prior attempts "
                    "failed to produce a parseable LABEL."
                )

        if run_critic:
            try:
                # Fix 2: pass kg_text; Fix 4: reasoning is truncated inside builder
                critic_prompt = _build_critic_prompt(
                    sample,
                    initial_label_for_review,
                    initial_reasoning_for_review,
                    majority_label_for_review,
                    task,
                    kg_text,
                )
                critic_msgs   = backend.build_messages(critic_prompt, image_paths)
                critic_resp   = backend.chat(critic_msgs, temperature=0.2, max_tokens=config.max_tokens, n=1)[0]
                critic_adj    = extract_confidence_adjustment(critic_resp)
                issues        = extract_critic_issues(critic_resp)
            except Exception as exc:
                print(f"\n  [WARN] Verifier Step3: {exc}")

        if task2_position_issue:
            issues.append(task2_position_issue)
        if step1_parse_failed:
            issues.append("Verifier Step 1 did not produce a parseable final LABEL line.")

        # agreement replaces verbal_conf as the base confidence.
        # verbal_conf is kept in the breakdown for reference only.
        pre_correction_conf = max(0.0, min(1.0, agreement + critic_adj))
        if step1_unresolved:
            pre_correction_conf = min(pre_correction_conf, 0.0)

        # â”€â”€ Self-correction â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        corrected = False
        label = label_s1
        corrected_label = None
        corrected_conf  = None
        correction_retry_response = None
        correction_label_only_response = None

        if (
            task == 2
            and task2_position_consistent is False
            and getattr(config, "enable_task2_tiebreaker", True)
        ):
            try:
                (
                    task2_tiebreaker_label,
                    task2_tiebreaker_conf,
                    task2_tiebreaker_response,
                    task2_tiebreaker_status,
                    task2_tiebreaker_reject_reason,
                ) = _run_task2_position_tiebreaker(
                    backend,
                    sample,
                    image_paths,
                    kg_text,
                    context_text,
                    plan,
                    config,
                    valid_labels,
                    label_s1,
                    task2_swap_corrected_label,
                    discrepancy_text=discrepancy_text,
                )
                task2_tiebreaker_used = True
                if task2_tiebreaker_label is not None:
                    corrected_label = task2_tiebreaker_label
                    corrected_conf = round(
                        max(0.0, min(0.9, task2_tiebreaker_conf or 0.65)),
                        3,
                    )
                    label = corrected_label
                    corrected = True
                    issues.append(
                        "Task 2 position tie-breaker resolved the original/swapped disagreement."
                    )
                else:
                    issues.append(
                        "Task 2 position tie-breaker was rejected; keeping the primary prediction."
                    )
            except Exception as exc:
                print(f"\n  [WARN] Task2 Position TieBreaker: {exc}")

        if (
            not corrected
            and not (
                task == 2
                and task2_position_consistent is False
                and task2_tiebreaker_used
                and task2_tiebreaker_label is None
            )
            and (pre_correction_conf < config.correction_threshold or label_s1 != majority_label)
            and issues
        ):
            try:
                correction_initial_label = initial_label_for_review
                correction_prompt = _build_correction_prompt(
                    sample,
                    correction_initial_label,
                    majority_label_for_review,
                    issues,
                    task,
                    kg_text,
                    context_text,
                    plan,
                    discrepancy_text=discrepancy_text,
                )
                correction_msgs = backend.build_messages(correction_prompt, image_paths)
                corr_resp = backend.chat(correction_msgs, temperature=0.1, max_tokens=config.max_tokens, n=1)[0]  # same as Step 1: full reasoning
                corrected_label = extract_label_or_none(corr_resp, valid_labels)
                if corrected_label is None and task == 2:
                    corrected_label, correction_retry_response, correction_label_only_response = (
                        _retry_task2_label(
                            backend,
                            sample,
                            image_paths,
                            kg_text,
                            context_text,
                            plan,
                            config,
                            valid_labels,
                            discrepancy_text=discrepancy_text,
                        )
                    )
                if corrected_label is None:
                    corrected_label = (
                        step1_fallback_label
                        or (majority_label if sampled_labels else None)
                        or (None if step1_unresolved else label_s1)
                    )
                if corrected_label is None:
                    raise ValueError("correction response did not contain a valid label")
                # Use agreement as corrected_conf base; verbal_conf is unreliable.
                corrected_conf  = round(max(0.0, min(1.0, agreement + 0.1)), 3)
                label     = corrected_label
                corrected = True
            except Exception as exc:
                print(f"\n  [WARN] Verifier Correction: {exc}")
                label = label_s1

        final_conf = corrected_conf if corrected else pre_correction_conf

        breakdown = {
            "step1_label":          step1_label_original,
            "verbal_conf":          round(verbal_conf, 3),   # informational only
            "step2_majority_label": majority_label,
            "step2_sampled_labels": sampled_labels,
            "agreement":            round(agreement, 3),     # replaces consistency_penalty
            "critic_adj":           round(critic_adj, 3),
            "critic_issues":        issues,
            "pre_correction_conf":  round(pre_correction_conf, 3),
            "corrected":            corrected,
            "corrected_label":      corrected_label,
            "corrected_conf":       corrected_conf,
            "final_conf":           round(final_conf, 3),
            "step1_response":        response,
            "step1_parse_failed":    step1_parse_failed,
            "step1_unresolved":       step1_unresolved,
            "step1_retry_used":       step1_retry_used,
            "step1_retry_response":   step1_retry_response,
            "step1_label_only_retry_used": step1_label_only_retry_used,
            "step1_label_only_response": step1_label_only_response,
            "step1_fallback_label":  step1_fallback_label,
            "initial_label_for_review": initial_label_for_review,
            "majority_label_for_review": majority_label_for_review,
            "consistency_parse_failures": consistency_parse_failures,
        }
        if task == 2:
            breakdown.update({
                "self_agreement_before_position": round(self_agreement_before_position, 3),
                "task2_swap_raw_label": task2_swap_raw_label,
                "task2_swap_corrected_label": task2_swap_corrected_label,
                "task2_swapped_kg_used": task2_swapped_kg_used,
                "task2_swap_retry_response": task2_swap_retry_response,
                "task2_swap_label_only_response": task2_swap_label_only_response,
                "task2_position_consistent": task2_position_consistent,
                "task2_position_agreement": task2_position_agreement,
                "task2_tiebreaker_used": task2_tiebreaker_used,
                "task2_tiebreaker_label": task2_tiebreaker_label,
                "task2_tiebreaker_conf": (
                    round(task2_tiebreaker_conf, 3)
                    if isinstance(task2_tiebreaker_conf, (int, float))
                    else None
                ),
                "task2_tiebreaker_response": task2_tiebreaker_response,
                "task2_tiebreaker_status": task2_tiebreaker_status,
                "task2_tiebreaker_reject_reason": task2_tiebreaker_reject_reason,
                "task2_correction_retry_response": correction_retry_response,
                "task2_correction_label_only_response": correction_label_only_response,
            })
        return label, final_conf, breakdown
