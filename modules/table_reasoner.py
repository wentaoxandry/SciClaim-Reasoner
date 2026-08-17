"""
TableReasoner: deterministic symbolic verification for numeric table claims.

Motivation:
  VLMs frequently make numeric reasoning errors on comparison/ranking/equality
  claims (e.g. "ratio within 1.783" when the actual ratio is 3.29, or
  "82.3 > 81.1" misread as equal). This module replaces that numeric reasoning
  with deterministic pandas computation, eliminating a major error class.

Pipeline (Task 1 only; Task 2 handled separately via _extract_task2_diff):
  1. Parse KG RELEVANT_VALUES → pandas DataFrame (rule-based, zero LLM calls)
  2. LLM call: claim + table summary → structured query JSON  (max_tokens=256)
  3. Execute query symbolically on DataFrame
  4. Return a "[Symbolic Verification]" block appended to kg_text in run_task1.py

Activation conditions:
  - parse_strategy == "table"  (figure evidence is skipped)
  - focus_type in {comparison, ranking, metric_value, numeric_fact}

Fallback:
  Any failure (parse error, entity mismatch, LLM JSON error) silently returns ""
  so downstream Verifier operates unchanged.
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Optional, Tuple

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False

if TYPE_CHECKING:
    from backend import VLMBackend
    from config import AgentConfig
    from .planner import Plan


# Focus types where symbolic reasoning applies (table evidence only)
_SYMBOLIC_FOCUS_TYPES = {"comparison", "ranking", "metric_value", "numeric_fact"}


# ── Prompt: claim → structured query JSON ─────────────────────────────────────

_QUERY_PARSE_PROMPT = """\
You are given a table (as row-column pairs) and a scientific claim.
Parse the claim into a JSON query for symbolic numeric verification.

Table data:
{table_data}

Claim: "{claim}"

Respond with ONLY a valid JSON object using these fields:
  "operation"     : one of "compare", "compare_less", "argmax", "argmin",
                    "rank", "equals", "threshold", "difference"  (required)
  "metric"        : exact column name from the table                (required)
  "entity1"       : exact row label for the primary entity          (string or null)
  "entity2"       : exact row label for the secondary entity        (string or null)
  "value"         : numeric value to check against                  (number or null)
  "tolerance"     : acceptable margin for equals/difference checks  (number, default 0.5)
  "rank_position" : expected rank, 1 = best                         (integer or null)
  "ascending"     : true if lower metric is better                  (boolean, default false)

Operation semantics:
  compare      → entity1[metric] > entity2[metric]
  compare_less → entity1[metric] < entity2[metric]
  argmax       → entity1 has the highest metric value in the table
  argmin       → entity1 has the lowest metric value in the table
  rank         → entity1 is at rank_position (1=best, ascending flag applies)
  equals       → |entity1[metric] - value| <= tolerance
  threshold    → entity1[metric] > value
  difference   → |entity1[metric] - entity2[metric] - value| <= tolerance

Use null for any field that does not apply to the claim.
Return ONLY the JSON, no explanation."""


# ── DataFrame builder ─────────────────────────────────────────────────────────

def _parse_relevant_values(kg_text: str):
    """
    Parse RELEVANT_VALUES section from KG text into a pandas DataFrame.

    KG format (from EvidenceParser):
        RELEVANT_VALUES:
        RowLabel | Column | Value
        ...

    Returns a pivot DataFrame (rows=entities, columns=metrics) or None on failure.
    """
    if not _PANDAS_AVAILABLE:
        return None

    match = re.search(
        r"RELEVANT_VALUES:(.*?)"
        r"(?=\n(?:BOLD_CELLS|KEY_OBSERVATIONS|HEADERS|ROW_LABELS)\s*:|\Z)",
        kg_text, re.I | re.DOTALL,
    )
    if not match:
        return None

    rows = []
    for line in match.group(1).strip().splitlines():
        line = line.strip().lstrip("-•* ")
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 3:
            row_label, col, value_str = parts
            # Strip common suffixes before numeric conversion
            clean = value_str.replace(",", "").replace("%", "").strip()
            try:
                rows.append((row_label, col, float(clean)))
            except ValueError:
                pass  # skip non-numeric cells (e.g. "N/A", "-")

    if not rows:
        return None

    from collections import defaultdict
    data: dict = defaultdict(dict)
    for row_label, col, value in rows:
        data[row_label][col] = value

    df = pd.DataFrame.from_dict(data, orient="index")
    df.index.name = "Entity"
    return df


# ── Symbolic executor ─────────────────────────────────────────────────────────

def _fuzzy_lookup(entity: Optional[str], df) -> Optional[str]:
    """Return the exact DataFrame index that matches entity (case-insensitive)."""
    if entity is None:
        return None
    if entity in df.index:
        return entity
    for idx in df.index:
        if str(idx).lower() == entity.lower():
            return idx
    return None


def _get_val(entity: Optional[str], metric: str, df) -> Optional[float]:
    """Retrieve the numeric value for a given entity row and metric column."""
    key = _fuzzy_lookup(entity, df)
    if key is None or metric not in df.columns:
        return None
    val = df.loc[key, metric]
    return float(val) if pd.notna(val) else None


def _execute_query(query: dict, df) -> Optional[Tuple[bool, str]]:
    """
    Execute symbolic query on DataFrame.

    Returns (result: bool, explanation: str) on success, None on failure
    (e.g. entity not found, column not found, unsupported operation).
    """
    op      = (query.get("operation") or "").lower().strip()
    metric  = query.get("metric")
    entity1 = query.get("entity1")
    entity2 = query.get("entity2")
    value   = query.get("value")
    tol     = float(query.get("tolerance") or 0.5)
    rank_pos = query.get("rank_position")
    ascending = bool(query.get("ascending", False))

    if not metric or metric not in df.columns:
        # Try case-insensitive column match
        for col in df.columns:
            if col.lower() == (metric or "").lower():
                metric = col
                break
        else:
            return None  # metric column not found

    e1_key = _fuzzy_lookup(entity1, df)
    e2_key = _fuzzy_lookup(entity2, df)

    def _fmt(v: Optional[float]) -> str:
        return f"{v:.4f}".rstrip("0").rstrip(".") if v is not None else "N/A"

    if op == "compare":
        v1, v2 = _get_val(e1_key, metric, df), _get_val(e2_key, metric, df)
        if v1 is None or v2 is None:
            return None
        result = v1 > v2
        return result, (
            f"{entity1}[{metric}]={_fmt(v1)} > {entity2}[{metric}]={_fmt(v2)}"
            f" → {result}"
        )

    if op == "compare_less":
        v1, v2 = _get_val(e1_key, metric, df), _get_val(e2_key, metric, df)
        if v1 is None or v2 is None:
            return None
        result = v1 < v2
        return result, (
            f"{entity1}[{metric}]={_fmt(v1)} < {entity2}[{metric}]={_fmt(v2)}"
            f" → {result}"
        )

    if op == "argmax":
        if e1_key is None:
            return None
        best_idx = df[metric].idxmax()
        result = best_idx == e1_key
        return result, (
            f"max {metric}={_fmt(df[metric].max())} → {best_idx},"
            f" claim says {entity1} → {result}"
        )

    if op == "argmin":
        if e1_key is None:
            return None
        best_idx = df[metric].idxmin()
        result = best_idx == e1_key
        return result, (
            f"min {metric}={_fmt(df[metric].min())} → {best_idx},"
            f" claim says {entity1} → {result}"
        )

    if op == "rank":
        if e1_key is None or rank_pos is None:
            return None
        ranks = df[metric].rank(ascending=ascending, method="min")
        if e1_key not in ranks.index:
            return None
        actual = int(ranks[e1_key])
        result = actual == int(rank_pos)
        return result, (
            f"{entity1}[{metric}] rank={actual},"
            f" claim says rank={rank_pos} → {result}"
        )

    if op == "equals":
        v1 = _get_val(e1_key, metric, df)
        if v1 is None or value is None:
            return None
        result = abs(v1 - float(value)) <= tol
        return result, (
            f"{entity1}[{metric}]={_fmt(v1)},"
            f" claim says ≈{value} (±{tol}) → {result}"
        )

    if op == "threshold":
        v1 = _get_val(e1_key, metric, df)
        if v1 is None or value is None:
            return None
        result = v1 > float(value)
        return result, (
            f"{entity1}[{metric}]={_fmt(v1)} > {value} → {result}"
        )

    if op == "difference":
        v1, v2 = _get_val(e1_key, metric, df), _get_val(e2_key, metric, df)
        if v1 is None or v2 is None or value is None:
            return None
        diff = abs(v1 - v2)
        result = abs(diff - float(value)) <= tol
        return result, (
            f"|{entity1}[{metric}]-{entity2}[{metric}]|"
            f"=|{_fmt(v1)}-{_fmt(v2)}|={_fmt(diff)},"
            f" claim says ≈{value} (±{tol}) → {result}"
        )

    return None  # unknown operation


# ── TableReasoner ─────────────────────────────────────────────────────────────

class TableReasoner:
    """
    Symbolic verification module for numeric table claims (Task 1).

    Returns a "[Symbolic Verification]" block (string) to append to kg_text
    before passing it to the Verifier, providing deterministic numeric grounding.
    Returns "" when the module is not applicable or fails (no-op).

    VLM call budget: +1 call (query parsing) when activated.
    """

    def reason(
        self,
        backend: "VLMBackend",
        sample: dict,
        kg_text: str,
        plan: "Plan",
        config: "AgentConfig",
    ) -> str:
        """
        Returns a symbolic verification block or "" to skip.

        Skips when:
          - pandas is not installed
          - evidence is a figure (parse_strategy != "table")
          - focus_type is not in the numeric set
          - KG has no parseable RELEVANT_VALUES
          - LLM returns unparseable JSON
          - entity/column names do not match the DataFrame
        """
        if not _PANDAS_AVAILABLE:
            return ""
        if plan.parse_strategy != "table":
            return ""
        if plan.focus_type not in _SYMBOLIC_FOCUS_TYPES:
            return ""
        if not kg_text:
            return ""
        # Skip Task 2 KG (two evidence sections); comparison handled by _extract_task2_diff
        if re.search(r"EVIDENCE_?ID_?[12]", kg_text, re.I):
            return ""

        try:
            return self._run(backend, sample, kg_text, config)
        except Exception as exc:
            print(f"\n  [WARN] TableReasoner: {exc}")
            return ""

    # ── Internal ───────────────────────────────────────────────────────────────

    def _run(
        self,
        backend: "VLMBackend",
        sample: dict,
        kg_text: str,
        config: "AgentConfig",
    ) -> str:
        # Step 1: build DataFrame from RELEVANT_VALUES
        df = _parse_relevant_values(kg_text)
        if df is None or df.empty:
            return ""

        # Build a compact, text-only table summary for the query-parsing prompt
        table_data_lines = [
            f"Columns (metrics): {list(df.columns)}",
            f"Rows (entities): {list(df.index)}",
        ]
        for idx, row in df.iterrows():
            vals = ", ".join(
                f"{col}={val}" for col, val in row.items() if pd.notna(val)
            )
            table_data_lines.append(f"  {idx}: {vals}")
        table_data = "\n".join(table_data_lines)

        # Step 2: LLM call — parse claim into structured query JSON
        prompt = _QUERY_PARSE_PROMPT.format(
            table_data=table_data,
            claim=sample["claim"],
        )
        messages = backend.build_messages(prompt, [])  # text-only, no images
        responses = backend.chat(messages, temperature=0.0, max_tokens=256, n=1)
        if not responses:
            return ""

        # Strip <think> blocks (Qwen3 thinking mode) then extract JSON
        raw = re.sub(r"<think>.*?</think>", "", responses[0], flags=re.DOTALL).strip()
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not json_match:
            return ""
        query = json.loads(json_match.group())

        # Step 3: symbolic execution
        result = _execute_query(query, df)
        if result is None:
            return ""

        is_supported, explanation = result
        verdict = "Supported" if is_supported else "Refuted"
        op = (query.get("operation") or "").lower().strip()

        # Surface reliability explicitly so the Verifier treats symbolic output
        # as a grounded numeric reference, not as a hard label override.
        _HIGH_CONFIDENCE_OPS = {"compare", "compare_less", "argmax", "argmin"}
        if op in _HIGH_CONFIDENCE_OPS:
            reliability = "high"
            verdict_line = f"SYMBOLIC_VERDICT: {verdict}\n"
            trust_note   = (
                "Use as strong numeric evidence only if the referenced row, "
                "column, and values match the structured table."
            )
        else:
            reliability = "medium"
            verdict_line = f"SYMBOLIC_VERDICT: uncertain\n"
            trust_note   = (
                "Use as a calculation aid only. Do not convert this directly "
                "into the final label."
            )

        return (
            f"\n[Symbolic Verification]\n"
            f"Operation : {op}\n"
            f"RELIABILITY: {reliability}\n"
            f"USED_VALUES: {explanation}\n"
            f"{verdict_line}"
            f"CAUTION: {trust_note}"
        )
