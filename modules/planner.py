"""
A. Planner -- rule-based task planning from sample metadata.

Analyses the claim text, evi_type, and use_context to produce a Plan
that controls every downstream module (EvidenceParser, ContextRetriever,
Verifier).  No VLM call is made here -- all decisions are keyword-based.

focus_type taxonomy (derived from analysis of 1099 dev-set claims):
  comparison    -- A outperforms/better/higher/lower than B
  trend         -- value increases/decreases as X changes
  metric_value  -- specific named metric (F1, AUROC, Avg accuracy...)
  numeric_fact  -- precise number with unit (16%, 2.23 GB, within 1.783)
  ranking       -- best/worst/first/second/highest/lowest row or bar
  descriptive   -- observational statement (covers the 32.7% OTHER category)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

FocusType = Literal[
    "comparison",
    "trend",
    "metric_value",
    "numeric_fact",
    "ranking",
    "descriptive",
]


@dataclass
class Plan:
    parse_strategy: str    # "table" | "figure"
    focus_type: FocusType
    need_context: bool     # use_context == "yes"  → prepend given context
    need_paper: bool       # use_context == "other sources" → BM25 only
    need_adversarial: bool # True → run CriticModule (Step 3)
    has_negation: bool     # claim contains negation → inject warning in Verifier


class Planner:
    """
    Rule-based planner. Produces a Plan with zero VLM calls.

    need_adversarial is True for comparison / ranking / metric_value claims
    because those have a concrete right answer that a single misread can flip.
    The Critic is most valuable for these types.
    Descriptive claims (need_adversarial=False) skip the Critic, saving one
    VLM call per ~33% of samples.
    """

    # Trailing \b removed from multi-word patterns: "outperforms", "increases" etc.
    # would not match \boutperform\b because the inflection breaks the word boundary.
    # Keeping only the leading \b ensures the keyword starts at a word boundary
    # while still matching all inflected forms (outperforms, improved, increasing...).
    _COMPARE_RE = re.compile(
        r"\b(outperform|better|higher|lower|larger|smaller|greater|more|less"
        r"|exceed|surpass|compared|versus|than|superior|inferior|improve|improvement|gains?)",
        re.I,
    )
    _TREND_RE = re.compile(
        r"\b(increase|decrease|grow|decline|rise|fall|drop|trend|monoton"
        r"|correlation|proportional|inverse)",
        re.I,
    )
    _METRIC_RE = re.compile(
        r"\b(accuracy|f1|bleu|rouge|auc|auroc|precision|recall|perplexity"
        r"|avg|average|score|rate|loss|error)\b",
        re.I,
    )
    _NUMERIC_RE = re.compile(
        r"\d+\.?\d*\s*(%|percent|times|fold|[kmgt]b\b)"  # "16%", "3 times", "2-fold", "2.23GB"
        r"|\bratio\b.*\d"                                  # "ratio is 0.5"
        r"|\bwithin\s+\d"                                  # "within 1.783"
        r"|\d\s*x\b",                                      # "3x improvement"
        re.I,
    )
    _NEGATION_RE = re.compile(
        r"\b(not|no|never|neither|nor|without|fail(s|ed)?|unable|cannot|can't"
        r"|does not|do not|did not|doesn't|don't|didn't)\b",
        re.I,
    )

    # Fix 6: removed best/worst -- too common in comparison contexts
    # ("achieves the best result compared to...") → would misclassify as ranking
    # Ranking signals are explicit ordinal positions or superlative axes only
    _RANK_RE = re.compile(
        r"\b(first|second|third|highest|lowest|top-?\d+|runner.?up)\b",
        re.I,
    )

    def plan(self, sample: dict) -> Plan:
        claim       = sample.get("claim", "")
        evi_type    = sample.get("evi_type", "table")
        use_context = sample.get("use_context", "no").lower().strip()

        focus_type = self._detect_focus_type(claim)

        return Plan(
            parse_strategy=evi_type,
            focus_type=focus_type,
            need_context=(use_context == "yes"),
            need_paper=(use_context == "other sources"),
            # Fix 3: only descriptive claims skip Critic -- all others benefit from adversarial review
            need_adversarial=(focus_type != "descriptive"),
            has_negation=bool(self._NEGATION_RE.search(claim)),
        )

    def _detect_focus_type(self, claim: str) -> FocusType:
        has_compare = bool(self._COMPARE_RE.search(claim))
        has_trend   = bool(self._TREND_RE.search(claim))
        has_metric  = bool(self._METRIC_RE.search(claim))
        has_numeric = bool(self._NUMERIC_RE.search(claim))
        has_rank    = bool(self._RANK_RE.search(claim))

        # Priority order: ranking > numeric_fact > trend > metric_value > comparison > descriptive
        if has_rank and not has_compare and not has_trend:
            return "ranking"
        if has_numeric and not has_compare:
            return "numeric_fact"
        if has_trend:
            return "trend"
        if has_metric:
            return "metric_value"
        if has_compare:
            return "comparison"
        return "descriptive"
