"""
Shared parsing helpers and constants for the SciClaimEval agent.
"""
from __future__ import annotations

import json
import re
from typing import List


DOMAIN_NAMES: dict[str, str] = {
    "ml":    "Machine Learning",
    "nlp":   "Natural Language Processing",
    "peerj": "Biomedical (PeerJ)",
}


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks produced by Qwen3 thinking mode."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_label_or_none(text: str, valid_labels: List[str]) -> str | None:
    text = strip_thinking(text)
    text_lower = text.lower()

    # Prefer explicit final-answer lines. Qwen-style thinking responses often
    # mention both "supported" and "refuted" while reasoning; a broad substring
    # match is biased toward the first valid label ("Supported").
    label_hits = list(
        re.finditer(
            r"(?im)^\s*(?:final\s+)?(?:answer|verdict|label)\s*:\s*([A-Za-z0-9_ -]+)",
            text,
        )
    )
    for m in reversed(label_hits):
        value = m.group(1).strip().strip(".,;:")
        value_lower = value.lower()
        for label in valid_labels:
            if label.lower() == value_lower or label.lower() in value_lower:
                return label

    # Next, use the last standalone label mention. This is safer than checking
    # valid_labels order because final verdicts usually appear near the end.
    standalone_hits: list[tuple[int, str]] = []
    for label in valid_labels:
        for m in re.finditer(rf"\b{re.escape(label.lower())}\b", text_lower):
            standalone_hits.append((m.start(), label))
    if standalone_hits:
        return max(standalone_hits, key=lambda item: item[0])[1]

    return None


def extract_label(text: str, valid_labels: List[str]) -> str:
    label = extract_label_or_none(text, valid_labels)
    if label is not None:
        return label
    return valid_labels[0]


def extract_verbal_confidence(text: str) -> float:
    text = strip_thinking(text)
    m = re.search(r"confidence\s*:\s*([0-9]*\.?[0-9]+)", text.lower())
    if m:
        return max(0.0, min(1.0, float(m.group(1))))
    return 0.7


def extract_confidence_adjustment(text: str) -> float:
    text = strip_thinking(text)
    m = re.search(r'"confidence_adjustment"\s*:\s*(-?[0-9]*\.?[0-9]+)', text)
    if m:
        return max(-0.4, min(0.1, float(m.group(1))))
    return 0.0


def extract_critic_issues(text: str) -> List[str]:
    text = strip_thinking(text)
    m = re.search(r'"issues"\s*:\s*(\[.*?\])', text, re.DOTALL)
    if m:
        try:
            issues = json.loads(m.group(1))
            return [i for i in issues if isinstance(i, str) and i.strip()]
        except json.JSONDecodeError:
            pass
    return []
