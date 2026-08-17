"""
Evidence discrepancy comparator.

This module compares two original evidence items before verification and
produces an auxiliary discrepancy report. It deliberately avoids dev-only
fields such as labels, operation names, claim_id_pair, or detail_others.

For both tables and figures, it compares the original PNG images. Official
.tex/.html table sources are intentionally not used for prediction. The output is not a final label and is
passed to downstream verifiers only as cautious auxiliary evidence.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from backend import VLMBackend
    from config import AgentConfig
    from .planner import Plan


_MAX_TABLE_CHARS = 10_000

_TABLE_PROMPT = """\
You compare two original table evidence items for scientific claim verification.

Use only the claim, caption, context, and the two table images. Do not
use or infer any dataset labels. Do not decide the final answer. Your report is
auxiliary and may be incomplete; the verifier will check it carefully.

Claim: "{claim}"
Caption: "{caption}"
Context: "{context}"

Check all possible discrepancies, including:
- changed cell values, units, percentages, p-values, or confidence intervals
- swapped rows, swapped columns, or swapped row/column labels
- added or removed rows/columns
- altered headers, metric names, datasets, groups, or conditions
- changed bold/underline/highlight/best markers
- changed ranking, comparison direction, trend, or metric scope
- any other discrepancy that could affect the claim


Return exactly this structured report:
[Evidence Discrepancy Comparator - Auxiliary]
Reliability: high/medium/low
Compared source: original PNG table images
Potential discrepancy types: <comma-separated types, or "unclear">
Claim-critical differences:
- <differences involving claim entities, metrics, values, ranking, direction, or scope>
Evidence_id_1 distinctive observations:
- <facts visible in evidence_id_1 that differ from evidence_id_2>
Evidence_id_2 distinctive observations:
- <facts visible in evidence_id_2 that differ from evidence_id_1>
Possible implications for verifier:
- <what the verifier should check; do not choose a final evidence ID>
Unclear or not comparable:
- <uncertain points, missing source content, or "none">"""

_FIGURE_PROMPT = """\
You compare two original figure evidence images for scientific claim verification.

Use only the claim, caption, context, and the two images. Do not use or infer
any dataset labels. Do not decide the final answer. Your report is auxiliary
and may be incomplete; the verifier will check it carefully.

Claim: "{claim}"
Caption: "{caption}"
Context: "{context}"

Check all possible discrepancies, including:
- legend label swaps, color/line/marker mapping changes
- category label swaps or x-axis label swaps
- graph flips, axis flips, changed axis scale or direction
- swapped panels/subfigures or graph content swaps
- changed bars, curves, points, trends, rankings, or approximate values
- changed annotations, significance markers, p-values, error bars, or labels
- added/removed visual elements
- any other discrepancy that could affect the claim

Return exactly this structured report:
[Evidence Discrepancy Comparator - Auxiliary]
Reliability: high/medium/low
Compared source: original PNG images
Potential discrepancy types: <comma-separated types, or "unclear">
Claim-critical differences:
- <differences involving claim entities, metrics, values, ranking, direction, or scope>
Evidence_id_1 distinctive observations:
- <facts visible in evidence_id_1 that differ from evidence_id_2>
Evidence_id_2 distinctive observations:
- <facts visible in evidence_id_2 that differ from evidence_id_1>
Possible implications for verifier:
- <what the verifier should check; do not choose a final evidence ID>
Unclear or not comparable:
- <uncertain points, unreadable content, or "none">"""

_PAIR_TABLE_PROMPT = """\
You compare two original table evidence items for scientific claim verification.

Use only the claim, captions, contexts, and the two table images. Do not
use or infer any dataset labels. Do not decide final Supported/Refuted labels.
Your report is auxiliary and may be incomplete; the pair adjudicator will check
each evidence item independently.

Claim: "{claim}"
Caption A: "{caption_a}"
Caption B: "{caption_b}"
Context A: "{context_a}"
Context B: "{context_b}"

Check all possible discrepancies, including:
- changed cell values, units, percentages, p-values, or confidence intervals
- swapped rows, swapped columns, or swapped row/column labels
- added or removed rows/columns
- altered headers, metric names, datasets, groups, or conditions
- changed bold/underline/highlight/best markers
- changed ranking, comparison direction, trend, or metric scope
- any other discrepancy that could affect the claim


Return exactly this structured report:
[Evidence Difference Comparator - Auxiliary]
Reliability: high/medium/low
Compared source: original PNG table images
Potential discrepancy types: <comma-separated types, or "unclear">
Claim-critical differences:
- <differences involving claim entities, metrics, values, ranking, direction, or scope>
Evidence A distinctive observations:
- <facts visible in Evidence A that differ from Evidence B>
Evidence B distinctive observations:
- <facts visible in Evidence B that differ from Evidence A>
Possible implications for pair adjudicator:
- <what to check independently for A and B; do not assign final labels>
Unclear or not comparable:
- <uncertain points, missing source content, or "none">"""

_PAIR_FIGURE_PROMPT = """\
You compare two original figure evidence images for scientific claim verification.

Use only the claim, captions, contexts, and the two images. Do not use or infer
any dataset labels. Do not decide final Supported/Refuted labels. Your report is
auxiliary and may be incomplete; the pair adjudicator will check each evidence
item independently.

Claim: "{claim}"
Caption A: "{caption_a}"
Caption B: "{caption_b}"
Context A: "{context_a}"
Context B: "{context_b}"

Check all possible discrepancies, including:
- legend label swaps, color/line/marker mapping changes
- category label swaps or x-axis label swaps
- graph flips, axis flips, changed axis scale or direction
- swapped panels/subfigures or graph content swaps
- changed bars, curves, points, trends, rankings, or approximate values
- changed annotations, significance markers, p-values, error bars, or labels
- added/removed visual elements
- any other discrepancy that could affect the claim

Return exactly this structured report:
[Evidence Difference Comparator - Auxiliary]
Reliability: high/medium/low
Compared source: original PNG images
Potential discrepancy types: <comma-separated types, or "unclear">
Claim-critical differences:
- <differences involving claim entities, metrics, values, ranking, direction, or scope>
Evidence A distinctive observations:
- <facts visible in Evidence A that differ from Evidence B>
Evidence B distinctive observations:
- <facts visible in Evidence B that differ from Evidence A>
Possible implications for pair adjudicator:
- <what to check independently for A and B; do not assign final labels>
Unclear or not comparable:
- <uncertain points, unreadable content, or "none">"""


def _truncate(text: str, max_chars: int = _MAX_TABLE_CHARS) -> str:
    if not text:
        return "(missing)"
    return text if len(text) <= max_chars else text[:max_chars] + "\n... [truncated]"


class EvidenceComparator:
    """Compare two evidence items using original evidence sources."""

    def compare(
        self,
        backend: "VLMBackend",
        sample: dict,
        data_dir: Path,
        image_paths: List[str],
        plan: "Plan",
        config: "AgentConfig",
    ) -> str:
        try:
            if plan.parse_strategy == "table":
                return self._compare_tables(backend, sample, image_paths, config)
            return self._compare_figures(backend, sample, image_paths, config)
        except Exception as exc:
            print(f"\n  [WARN] EvidenceComparator: {exc}")
            return ""

    def compare_task1_pair(
        self,
        backend: "VLMBackend",
        sample_a: dict,
        sample_b: dict,
        data_dir: Path,
        image_paths: List[str],
        config: "AgentConfig",
    ) -> str:
        """Compare original evidence for a Task 1 same-claim pair."""
        try:
            evi_type = sample_a.get("evi_type") or sample_b.get("evi_type", "figure")
            if evi_type == "table":
                return self._compare_task1_pair_tables(
                    backend, sample_a, sample_b, image_paths, config
                )
            return self._compare_task1_pair_figures(
                backend, sample_a, sample_b, image_paths, config
            )
        except Exception as exc:
            print(f"\n  [WARN] EvidenceComparator Task1 pair: {exc}")
            return ""

    def _compare_tables(
        self,
        backend: "VLMBackend",
        sample: dict,
        image_paths: List[str],
        config: "AgentConfig",
    ) -> str:
        prompt = _TABLE_PROMPT.format(
            claim=sample.get("claim", ""),
            caption=sample.get("caption", ""),
            context=sample.get("context", ""),
        )
        messages = backend.build_messages(prompt, image_paths)
        responses = backend.chat(
            messages,
            temperature=0.0,
            max_tokens=getattr(config, "comparator_max_tokens", 1024),
            n=1,
            enable_thinking=False,
        )
        return responses[0] if responses else ""

    def _compare_figures(
        self,
        backend: "VLMBackend",
        sample: dict,
        image_paths: List[str],
        config: "AgentConfig",
    ) -> str:
        prompt = _FIGURE_PROMPT.format(
            claim=sample.get("claim", ""),
            caption=sample.get("caption", ""),
            context=sample.get("context", ""),
        )
        messages = backend.build_messages(prompt, image_paths)
        responses = backend.chat(
            messages,
            temperature=0.0,
            max_tokens=getattr(config, "comparator_max_tokens", 1024),
            n=1,
            enable_thinking=False,
        )
        return responses[0] if responses else ""

    def _compare_task1_pair_tables(
        self,
        backend: "VLMBackend",
        sample_a: dict,
        sample_b: dict,
        image_paths: List[str],
        config: "AgentConfig",
    ) -> str:
        prompt = _PAIR_TABLE_PROMPT.format(
            claim=sample_a.get("claim", ""),
            caption_a=sample_a.get("caption", ""),
            caption_b=sample_b.get("caption", ""),
            context_a=sample_a.get("context", ""),
            context_b=sample_b.get("context", ""),
        )
        messages = backend.build_messages(prompt, image_paths)
        responses = backend.chat(
            messages,
            temperature=0.0,
            max_tokens=getattr(config, "comparator_max_tokens", 1024),
            n=1,
            enable_thinking=False,
        )
        return responses[0] if responses else ""

    def _compare_task1_pair_figures(
        self,
        backend: "VLMBackend",
        sample_a: dict,
        sample_b: dict,
        image_paths: List[str],
        config: "AgentConfig",
    ) -> str:
        prompt = _PAIR_FIGURE_PROMPT.format(
            claim=sample_a.get("claim", ""),
            caption_a=sample_a.get("caption", ""),
            caption_b=sample_b.get("caption", ""),
            context_a=sample_a.get("context", ""),
            context_b=sample_b.get("context", ""),
        )
        messages = backend.build_messages(prompt, image_paths)
        responses = backend.chat(
            messages,
            temperature=0.0,
            max_tokens=getattr(config, "comparator_max_tokens", 1024),
            n=1,
            enable_thinking=False,
        )
        return responses[0] if responses else ""

    def _read_original_table(self, data_dir: Path, png_rel_path: str) -> str:
        if not png_rel_path:
            return ""
        base = png_rel_path.replace("tables_png/", "tables/").rsplit(".", 1)[0]
        candidates = [
            data_dir / f"{base}.tex",
            data_dir / f"{base}.html",
        ]
        for path in candidates:
            if path.exists():
                try:
                    return path.read_text(encoding="utf-8")
                except OSError:
                    return ""
        return ""

    def _read_task1_original_table(self, data_dir: Path, sample: dict) -> str:
        original = sample.get("evi_path_original")
        candidates = []
        if original:
            candidates.append(data_dir / original)
        evi_path = sample.get("evi_path", "")
        if evi_path:
            base = evi_path.replace("tables_png/", "tables/").rsplit(".", 1)[0]
            candidates.extend([data_dir / f"{base}.tex", data_dir / f"{base}.html"])
        for path in candidates:
            if path.exists():
                try:
                    return path.read_text(encoding="utf-8")
                except OSError:
                    return ""
        return ""
